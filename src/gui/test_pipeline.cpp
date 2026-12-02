// Unit tests for the GUI command generation and script round trip.
#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QTemporaryDir>
#include <cstdio>
#include <cstdlib>
#include <QFileInfo>

#include "pipeline.hpp"

using namespace pagani_gui;

static int failures = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                             \
        }                                                                           \
    } while (0)

static bool same(const Settings& a, const Settings& b) { return a.toJson() == b.toJson(); }

static const Command* find(const QVector<Command>& cmds, const QString& exe) {
    for (const auto& c : cmds)
        if (QFileInfo(c.program).baseName() == exe) return &c;
    return nullptr;
}

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    // helper mode for the Python end-to-end test: print the script for a settings file
    if (argc == 4 && QString(argv[1]) == "--script") {
        QFile f(argv[2]);
        Settings s;
        if (!f.open(QIODevice::ReadOnly) || !Settings::fromJson(QString::fromUtf8(f.readAll()), s)) return 2;
        const QStringList errors = validate(s);
        if (!errors.isEmpty()) {
            std::fprintf(stderr, "%s\n", errors.join("\n").toLocal8Bit().constData());
            return 3;
        }
        std::printf("%s", buildScript(s, argv[3], "12345").toLocal8Bit().constData());
        return 0;
    }
    QTemporaryDir tmp;
    QDir(tmp.path()).mkpath("data dir/unweighted");
    QDir(tmp.path()).mkpath("data dir/weighted");
    QFile mask(tmp.filePath("data dir/my mask.nii"));
    mask.open(QIODevice::WriteOnly);
    mask.write("x");
    mask.close();
    const QString appDir = tmp.filePath("PAGANI app");

    const QString previewPath = tmp.filePath("preview");
    CHECK(QDir().mkpath(previewPath));
    CHECK(denseMatrixEstimate(previewPath).isEmpty());
    QFile previewFile(QDir(previewPath).filePath("small.csr"));
    CHECK(previewFile.open(QIODevice::WriteOnly));
    // Four isolated, weighted nodes: five row offsets, zero columns and zero weights.
    previewFile.write(QByteArray::fromHex("05000000") + QByteArray(28, char(0)));
    previewFile.close();
    CHECK(denseMatrixEstimate(previewPath).contains("64 bytes"));
    CHECK(previewFile.open(QIODevice::WriteOnly | QIODevice::Truncate));
    previewFile.write(QByteArray::fromHex("05000000"));
    previewFile.close();
    CHECK(denseMatrixEstimate(previewPath).contains("unavailable"));

    Settings s;
    s.workingDir = tmp.filePath("data dir");
    s.maskFile = mask.fileName();
    s.maskThreshold = "0.3";
    s.construct = true;
    s.thresholds = "0.3 0.4";
    s.globalLp = true;
    s.nodalEfficiency = true;
    s.globalCp = true;
    s.gamma = s.lambda = s.sigma = true;
    s.modularity = true;
    s.participation = true;
    s.degree = s.betweenness = s.eigenvector = s.nodalCp = true;
    CHECK(validate(s).isEmpty());

    // G-01: correlation threshold passed as "r"
    auto cmds = buildCommands(s, appDir);
    const Command* cm = find(cmds, "CUCorMat");
    CHECK(cm && cm->args.size() == 8 && cm->args[5] == "r" && cm->args[3] == "n");
    s.sparsityThreshold = true;
    s.thresholds = "5 10";
    cmds = buildCommands(s, appDir);
    cm = find(cmds, "CUCorMat");
    CHECK(cm && cm->args[5] == "s");
    // Lp flags and random networks
    const Command* lp = find(cmds, "CUBFW_Lp");
    CHECK(lp && lp->args[1] == "10" && lp->args[2] == "gnl");
    const Command* cp = find(cmds, "Cp");
    CHECK(cp && cp->args.size() == 3 && cp->args[2] == "gnk");
    CHECK(find(cmds, "SmallWorldProperty") && find(cmds, "PC_CPU") && find(cmds, "CUBC") && find(cmds, "ConvertNII"));
    CHECK(cmds.last().program.contains("ConvertNII"));

    // G-02: weighted networks use exefiles_weighted for every tool
    s.weighted = true;
    s.betweenness = false;
    cmds = buildCommands(s, appDir);
    for (const auto& c : cmds) CHECK(c.program.contains("exefiles_weighted"));
    cp = find(cmds, "Cp");
    CHECK(cp && cp->args.size() == 4 && cp->args[2] == "2");
    s.betweenness = true;
    CHECK(validate(s).isEmpty());
    for (const QString& backend : QStringList{"auto", "cpu", "gpu", "calibrate"}) {
        s.bcBackend = backend;
        s.bcThreads = 4;
        const auto commands = buildCommands(s, appDir);
        const auto* bc = find(commands, backend == "cpu" || backend == "auto" ? "CUBC" : "CUBC_GPU");
        CHECK(bc && bc->args.contains(backend) && bc->args.last() == "4");
        Settings back;
        CHECK(parseScript(buildScript(s, appDir), back, nullptr) && same(s, back));
    }
    s.betweenness = false;

    // G-03: nodal efficiency alone still converts to NIfTI
    Settings n1;
    n1.workingDir = s.workingDir;
    n1.maskFile = s.maskFile;
    n1.weighted = true;
    n1.nodalEfficiency = true;
    cmds = buildCommands(n1, appDir);
    CHECK(cmds.size() == 2 && cmds[1].program.contains("ConvertNII"));

    for (bool weighted : {false, true}) {
        Settings eg;
        eg.workingDir = s.workingDir;
        eg.weighted = weighted;
        eg.globalEfficiency = true;
        const auto commands = buildCommands(eg, appDir);
        CHECK(validate(eg).isEmpty());
        CHECK(commands.size() == 1 && commands.first().args.last() == "e");
        Settings restored;
        const QString script = buildScript(eg, appDir);
        CHECK(parseScript(script, restored, nullptr) && same(restored, eg));
        QStringList lines = script.split("\r\n");
        lines.removeAt(2);  // exercise command-based import without the settings comment
        CHECK(parseScript(lines.join("\r\n"), restored, nullptr) && restored.globalEfficiency);
        CHECK(!restored.nodalEfficiency && !restored.globalLp);
    }

    for (bool weighted : {false, true}) {
        Settings paths = n1;
        paths.weighted = weighted;
        paths.globalEfficiency = paths.globalLp = paths.lambda = true;
        paths.sparseWeightedPaths = true;
        const auto commands = buildCommands(paths, appDir);
        QStringList expected{networkDirectory(paths), paths.randomNetworks, "genl"};
        if (weighted) expected << "--sparse";
        CHECK(commands.size() == 2 && commands.first().args == expected);
        CHECK(!commands.last().args.contains("--sparse"));
        const QString script = buildScript(paths, appDir);
        Settings restored;
        CHECK(parseScript(script, restored, nullptr) && same(paths, restored));
        QStringList lines = script.split("\r\n");
        lines.removeAt(2);
        CHECK(parseScript(lines.join("\r\n"), restored, nullptr));
        CHECK(restored.sparseWeightedPaths == weighted && buildCommands(restored, appDir).first().args == expected);
    }
    Settings oldPaths;
    CHECK(Settings::fromJson(R"({"weighted":true,"globalLp":true})", oldPaths) && !oldPaths.sparseWeightedPaths);
    CHECK(!buildCommands(oldPaths, appDir).first().args.contains("--sparse"));

    // Portable exports resolve paths at reload time, including scripts saved in the data folder.
    Settings portable = s;
    portable.workingDir = tmp.filePath("project/data");
    portable.maskFile = tmp.filePath("project/masks/with % signs.nii");
    const QString scriptFile = portable.workingDir + "/job.bat";
    const QString portableText = buildScript(portable, appDir, "4242", scriptFile);
    CHECK(isPortableScript(portableText.toUtf8()));
    CHECK(!portableText.contains(tmp.path()) && portableText.contains("PAGANI_SEED=4242"));
    const QString movedScript = tmp.filePath("moved/data/job.bat");
    Settings moved;
    QString importMessage;
    CHECK(parseScript(portableText, moved, &importMessage, movedScript));
    CHECK(QDir::fromNativeSeparators(moved.workingDir) == tmp.filePath("moved/data"));
    CHECK(QDir::fromNativeSeparators(moved.maskFile) == tmp.filePath("moved/masks/with % signs.nii"));
    QStringList plainPortable = portableText.split("\r\n");
    plainPortable.removeAt(2);
    CHECK(parseScript(plainPortable.join("\r\n"), moved, &importMessage, movedScript));
    CHECK(!importMessage.contains("Ignored lines"));
    CHECK(QDir::fromNativeSeparators(moved.workingDir) == tmp.filePath("moved/data"));
    CHECK(QDir::fromNativeSeparators(moved.maskFile) == tmp.filePath("moved/masks/with % signs.nii"));
    Settings metricOnly;
    metricOnly.workingDir = portable.workingDir;
    metricOnly.globalLp = true;
    QStringList metricLines = buildScript(metricOnly, appDir, {}, scriptFile).split("\r\n");
    metricLines.removeAt(2);
    CHECK(parseScript(metricLines.join("\r\n"), moved, nullptr, movedScript));
    CHECK(QDir::fromNativeSeparators(moved.workingDir) == tmp.filePath("moved/data"));
#ifdef Q_OS_WIN
    portable.maskFile = "Y:/other/mask.nii";
    CHECK(buildScript(portable, "Z:/app", {}, "Z:/job.bat").isEmpty());
#endif

    Settings summarySettings;
    summarySettings.workingDir = tmp.filePath("汇总 results");
    const QString summaryDir = networkDirectory(summarySettings);
    CHECK(QDir().mkpath(summaryDir));
    const QString name = QStringLiteral("样本.01");
    const QString stem = QDir(summaryDir).filePath(name);
    auto put = [](const QString& path, const QByteArray& bytes) {
        QFile f(path);
        return f.open(QIODevice::WriteOnly) && f.write(bytes) == bytes.size() && f.flush();
    };
    const QString dest = tmp.filePath("summary.tsv");
    QString summaryMessage;
    CHECK(!exportNetworkSummary(summarySettings, dest, summaryMessage) && !QFileInfo::exists(dest));
    CHECK(put(stem + ".csr", QByteArray::fromHex("05000000") + QByteArray(24, char(0))));
    CHECK(put(stem + "_Lp.txt", "inf\n2.5\n"));
    CHECK(put(stem + "_cp.txt", "0.125000\n0.75\n"));
    CHECK(put(stem + "_leff.txt", "0.234567\n0.987654\n"));
    CHECK(put(stem + "_leff_norm.txt", "3.2\n"));
    CHECK(put(stem + "_assort.txt", "-0.375\n"));
    CHECK(exportNetworkSummary(summarySettings, dest, summaryMessage));
    QFile table(dest);
    CHECK(table.open(QIODevice::ReadOnly));
    const QByteArray expected = "network_file\tnodes\tglobal_efficiency\tLp\tundirected_edges\tdensity_pct\tmean_degree\tCp\tmean_local_efficiency\tassortativity\n\"" + name.toUtf8() + ".csr\"\t4\t\tinf\t0\t0\t0\t0.125000\t0.234567\t-0.375\n";
    CHECK(table.readAll() == expected);
    table.close();
    CHECK(put(stem + "_assort.txt", "invalid\n"));
    CHECK(!exportNetworkSummary(summarySettings, dest, summaryMessage) && summaryMessage.contains("_assort.txt"));
    CHECK(put(stem + "_assort.txt", "nan\n"));
    CHECK(QFile::remove(stem + "_leff.txt"));
    CHECK(put(stem + "_global_efficiency.txt", "missing-value\n"));
    CHECK(!exportNetworkSummary(summarySettings, dest, summaryMessage) && summaryMessage.contains("_global_efficiency.txt"));
    CHECK(put(stem + "_global_efficiency.txt", "0\n"));
    CHECK(put(stem + ".csr", QByteArray::fromHex("05000000")));
    CHECK(!exportNetworkSummary(summarySettings, dest, summaryMessage) && summaryMessage.contains(".csr"));
    CHECK(table.open(QIODevice::ReadOnly) && table.readAll() == expected);
    table.close();

    // One node has no possible pairs. One stored arc in a two-node graph has no undirected count.
    CHECK(put(stem + ".csr", QByteArray::fromHex("02000000") + QByteArray(12, char(0))));
    CHECK(exportNetworkSummary(summarySettings, dest, summaryMessage));
    CHECK(table.open(QIODevice::ReadOnly) && table.readAll().endsWith("\t1\t0\tinf\t0\t0\t0\t0.125000\t\tnan\n"));
    table.close();
    CHECK(put(stem + ".csr", QByteArray::fromHex("030000000000000001000000010000000100000001000000")));
    CHECK(exportNetworkSummary(summarySettings, dest, summaryMessage) && summaryMessage.contains("topology left blank"));
    CHECK(table.open(QIODevice::ReadOnly) && table.readAll().endsWith("\t2\t0\tinf\t\t\t\t0.125000\t\tnan\n"));
    table.close();

    // dependency validation
    Settings bad = n1;
    bad.sigma = true;
    CHECK(!validate(bad).isEmpty());
    bad = n1;
    bad.participation = true;
    CHECK(!validate(bad).isEmpty());
    bad = n1;
    bad.construct = true;
    bad.thresholds = "1.5";
    CHECK(!validate(bad).isEmpty());
    bad.thresholds = "-0.1";
    CHECK(!validate(bad).isEmpty());  // weighted networks need positive weights
    bad.weighted = false;
    CHECK(validate(bad).isEmpty());

    // script round trip (paths with spaces)
    for (int variant = 0; variant < 4; ++variant) {
        Settings t = s;
        t.weighted = variant & 1;
        t.highResolution = variant == 2;
        t.groupNetwork = variant == 1;
        t.fisherAverage = variant == 1;
        t.saveCorMatrix = variant == 3;
        t.modularityAlgorithm = variant % 3;
        t.cpType = variant == 3 ? 1 : 2;
        const QString script = buildScript(t, appDir, "4242");
        CHECK(script.contains("\"" + QDir::toNativeSeparators(t.workingDir) + "\""));
        // one seed for all tools when random networks are used
        CHECK(script.contains("if not defined PAGANI_SEED set \"PAGANI_SEED=4242\"") == usesRandomNetworks(t));
        Settings back;
        QString msg;
        CHECK(parseScript(script, back, &msg));
        CHECK(same(t, back));
    }

    // random-network seed only when random networks are analysed
    {
        Settings t = s;
        CHECK(usesRandomNetworks(t));
        t.gamma = t.lambda = t.sigma = t.modularity = false;
        CHECK(!usesRandomNetworks(t));
        CHECK(!buildScript(t, appDir, "4242").contains("PAGANI_SEED"));
        t.modularity = true;
        t.randomNetworks = "0";
        CHECK(!usesRandomNetworks(t));
        CHECK(newRandomSeed() != newRandomSeed());
    }

    // M10 operates directly on CSR and shares the random-network stream.
    for (bool weighted : {false, true}) {
        Settings mixing;
        mixing.workingDir = s.workingDir;
        mixing.weighted = weighted;
        mixing.assortativity = true;
        CHECK(validate(mixing).isEmpty());
        CHECK(buildCommands(mixing, appDir).size() == 1);
        CHECK(!usesRandomNetworks(mixing));

        mixing.assortativity = false;
        mixing.richClub = true;
        mixing.randomNetworks.clear();
        CHECK(validate(mixing).isEmpty());
        auto commands = buildCommands(mixing, appDir);
        CHECK(commands.size() == 1 &&
              commands.first().args == (QStringList{networkDirectory(mixing), "0"}));
        CHECK(!buildScript(mixing, appDir, "4242").contains("PAGANI_SEED"));
        CHECK(!usesRandomNetworks(mixing));

        mixing.assortativity = true;
        mixing.richClubMax = "8";
        mixing.randomNetworks = "3";
        const QString script = buildScript(mixing, appDir, "4242");
        CHECK(script.contains("PAGANI_SEED=4242"));
        CHECK(usesRandomNetworks(mixing));
        commands = buildCommands(mixing, appDir);
        CHECK(commands.size() == 2 &&
              commands.first().program == toolPath(appDir, weighted, "Assortativity") &&
              commands.last().program == toolPath(appDir, weighted, "RichClub") &&
              commands.last().args == (QStringList{networkDirectory(mixing), "3", "8"}));
        Settings back;
        CHECK(parseScript(script, back, nullptr) && same(mixing, back));

        QStringList lines = script.split("\r\n");
        lines.removeAt(2);  // remove the embedded JSON
        QString message;
        CHECK(parseScript(lines.join("\r\n"), back, &message));
        CHECK(!message.contains("Ignored lines"));
        CHECK(back.weighted == weighted && back.assortativity && back.richClub);
        CHECK(back.randomNetworks == "3" && back.richClubMax == "8");
        CHECK(networkDirectory(back) == networkDirectory(mixing));

        for (const QString& badCount : QStringList{"-1", "2.5", "a", "100001", "2147483648"}) {
            Settings invalid = mixing;
            invalid.randomNetworks = badCount;
            CHECK(validate(invalid).join(" ").contains("Random networks"));
        }
        for (const QString& badLevel : QStringList{"0", "-1", "2.1", "a", "2147483648"}) {
            Settings invalid = mixing;
            invalid.richClubMax = badLevel;
            CHECK(validate(invalid).join(" ").contains("Rich-club Max k"));
        }
        mixing.randomNetworks = "100000";
        mixing.richClubMax = "2147483647";
        CHECK(validate(mixing).isEmpty());
        mixing.randomNetworks = "00";
        CHECK(!usesRandomNetworks(mixing));
        CHECK(validate(mixing).isEmpty());
        mixing.gamma = true;
        CHECK(!validate(mixing).isEmpty());
        mixing.gamma = false;
        mixing.workingDir = tmp.path();
        CHECK(validate(mixing).join(" ").contains("Network folder"));
    }
    {
        Settings old;
        CHECK(Settings::fromJson(R"({"version":"2.1","globalCp":true})", old));
        CHECK(old.globalCp && !old.assortativity && !old.richClub && old.richClubMax.isEmpty());
    }

    // Local efficiency runs as one command for any combination of outputs.
    for (bool weighted : {false, true}) {
        Settings leff;
        leff.weighted = weighted;
        leff.workingDir = s.workingDir;
        leff.globalLocalEfficiency = true;
        leff.scaleLocalEfficiencyWeights = true;
        CHECK(validate(leff).isEmpty());
        auto commands = buildCommands(leff, appDir);
        CHECK(commands.size() == 1 && commands.first().program == toolPath(appDir, weighted, "LocalEfficiency"));
        QStringList expected{networkDirectory(leff), "0", "g"};
        if (weighted) expected << "--normalize-weights";
        CHECK(commands.size() == 1 && commands.first().args == expected);
        CHECK(!usesRandomNetworks(leff));

        leff.globalLocalEfficiency = false;
        leff.normalizedLocalEfficiency = true;
        for (const QString& invalid : QStringList{"", "0", "-1", "2.5", "100001"}) {
            leff.randomNetworks = invalid;
            CHECK(!validate(leff).isEmpty());
        }
        leff.randomNetworks = "4";
        CHECK(validate(leff).isEmpty());
        commands = buildCommands(leff, appDir);
        CHECK(commands.size() == 1 && commands.first().args.mid(1, 2) == (QStringList{"4", "r"}));

        leff.nodalLocalEfficiency = true;
        CHECK(validate(leff).join(" ").contains("Mask file"));
        leff.maskFile = s.maskFile;
        leff.globalLocalEfficiency = true;
        leff.construct = true;
        leff.sparsityThreshold = true;
        leff.thresholds = "10";
        CHECK(validate(leff).isEmpty());
        commands = buildCommands(leff, appDir);
        CHECK(commands.size() == 3 && find(commands, "CUCorMat") == &commands.first() &&
              find(commands, "LocalEfficiency") == &commands[1] && find(commands, "ConvertNII") == &commands.last());
        CHECK(find(commands, "LocalEfficiency") &&
              find(commands, "LocalEfficiency")->args.mid(1, 2) == (QStringList{"4", "gnr"}));
        const auto script = buildScript(leff, appDir, "4242");
        CHECK(script.contains("PAGANI_SEED=4242"));
        Settings back;
        CHECK(parseScript(script, back, nullptr) && same(leff, back));
        QStringList lines = script.split("\r\n");
        lines.removeAt(2);
        CHECK(parseScript(lines.join("\r\n"), back, nullptr));
        CHECK(back.construct && back.weighted == weighted && back.globalLocalEfficiency &&
              back.nodalLocalEfficiency && back.normalizedLocalEfficiency && back.randomNetworks == "4" &&
              back.scaleLocalEfficiencyWeights == weighted);

        leff.globalLocalEfficiency = leff.normalizedLocalEfficiency = false;
        commands = buildCommands(leff, appDir);
        CHECK(find(commands, "LocalEfficiency") &&
              find(commands, "LocalEfficiency")->args.mid(1, 2) == (QStringList{"0", "n"}));
    }
    {
        Settings old;
        CHECK(Settings::fromJson(R"({"version":"2.1","globalCp":true})", old));
        CHECK(old.globalCp && !old.globalLocalEfficiency && !old.nodalLocalEfficiency &&
              !old.normalizedLocalEfficiency && !old.scaleLocalEfficiencyWeights);
    }

    // command parsing without the embedded settings (older scripts)
    {
        Settings t = s;
        t.weighted = false;
        t.betweenness = true;
        t.groupNetwork = true;
        t.fisherAverage = true;
        QString script = buildScript(t, appDir);
        QStringList lines = script.split("\r\n");
        for (int i = lines.size() - 1; i >= 0; --i)
            if (lines[i].startsWith("rem PAGANI-SETTINGS")) lines.removeAt(i);
        Settings back;
        QString msg;
        CHECK(parseScript(lines.join("\r\n"), back, &msg));
        CHECK(back.construct && back.groupNetwork && back.fisherAverage && back.sparsityThreshold);
        CHECK(back.thresholds == "5 10");
        CHECK(back.globalLp && back.nodalEfficiency && back.lambda && back.gamma && back.sigma);
        CHECK(back.modularity && back.participation && back.degree && back.betweenness && back.eigenvector);
        CHECK(QDir::cleanPath(back.workingDir) == QDir::cleanPath(QDir::toNativeSeparators(t.workingDir)) ||
              QDir::fromNativeSeparators(back.workingDir) == QDir::fromNativeSeparators(t.workingDir));
        CHECK(back.maskFile == QDir::toNativeSeparators(t.maskFile));
    }

    // PAGANI 1.x / 2.0 scripts shipped with the old package
    if (argc > 1) {
        for (const char* name : {"script.bat", "scriptweighted.bat", "script_test.bat"}) {
            QFile f(QDir(argv[1]).filePath(name));
            if (!f.open(QIODevice::ReadOnly)) continue;
            Settings back;
            QString msg;
            CHECK(parseScript(QString::fromLocal8Bit(f.readAll()), back, &msg));
            if (QString(name) == "script.bat") {
                CHECK(!back.weighted && back.construct && back.groupNetwork && !back.fisherAverage);
                CHECK(back.workingDir == "E:/revised/data/4mm" || back.workingDir == "E:\\revised\\data\\4mm");
                CHECK(back.globalLp && back.lambda && back.gamma && back.sigma && back.modularity && back.betweenness);
            }
            if (QString(name) == "scriptweighted.bat") {
                CHECK(back.weighted && back.construct && back.sparsityThreshold);
                CHECK(back.globalCp && back.nodalCp && back.cpType == 2 && back.degree && back.eigenvector);
            }
        }
    }

    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all GUI pipeline checks passed\n");
    return 0;
}
