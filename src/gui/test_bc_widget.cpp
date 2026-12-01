// Exercise Qt's weighted betweenness and mixing-metric controls.
#include "mainwindow.hpp"
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QElapsedTimer>
#include <QEvent>
#include <QEventLoop>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QSettings>
#include <QTemporaryDir>
#include <QTimer>
#include <cstdio>

// Offscreen acceptance of the real Save, Load and Run slots. Run this mode in
// a test package directory next to the real exefiles folders.
static bool chooseFile(MainWindow& window, const char* action, const QString& path) {
    bool opened = false;
    QTimer select;
    QObject::connect(&select, &QTimer::timeout, &window, [&] {
        auto* modal = QApplication::activeModalWidget();
        if (auto* dialog = qobject_cast<QFileDialog*>(modal); dialog && !opened) {
            dialog->setDirectory(QFileInfo(path).absolutePath());
            if (auto* filename = dialog->findChild<QLineEdit*>("fileNameEdit")) {
                opened = true;
                filename->setText(QFileInfo(path).fileName());
                QMetaObject::invokeMethod(dialog, "accept");
            }
        } else if (auto* message = qobject_cast<QMessageBox*>(modal)) {
            message->reject();
        }
    });
    QTimer timeout;
    timeout.setSingleShot(true);
    QObject::connect(&timeout, &QTimer::timeout, &window, [] {
        if (auto* modal = QApplication::activeModalWidget()) modal->close();
    });
    select.start(25);
    timeout.start(5000);
    return QMetaObject::invokeMethod(&window, action) && opened;
}

// Qt 5.15.2 on Windows asks the platform for a native system menu when
// showing QMessageBox. The offscreen backend has no native menu.
class WorkflowMessageFilter : public QObject {
public:
    bool dismissed = false;

    bool eventFilter(QObject* receiver, QEvent* event) override {
        if (event->type() == QEvent::Show) {
            if (auto* message = qobject_cast<QMessageBox*>(receiver)) {
                QTimer::singleShot(0, message, [this, message] {
                    message->done(QMessageBox::Ok);
                    dismissed = true;
                });
                return true;
            }
        }
        return false;
    }
};

static int localEfficiencyWorkflow(const QString& settingsPath, const QString& scriptPath) {
    WorkflowMessageFilter messages;
    qApp->installEventFilter(&messages);
    QFile input(settingsPath);
    pagani_gui::Settings expected;
    if (!input.open(QIODevice::ReadOnly) || !pagani_gui::Settings::fromJson(
            QString::fromUtf8(input.readAll()), expected)) return 20;
    QSettings().setValue("lastSettings", expected.toJson());
    MainWindow window;
    window.show();
    auto* mean = window.findChild<QCheckBox*>("globalLocalEfficiency");
    auto* nodal = window.findChild<QCheckBox*>("nodalLocalEfficiency");
    auto* normalize = window.findChild<QCheckBox*>("normalizedLocalEfficiency");
    auto* scale = window.findChild<QCheckBox*>("scaleLocalEfficiencyWeights");
    auto* random = window.findChild<QLineEdit*>("randomNetworks");
    auto* type = window.findChild<QComboBox*>("networkType");
    if (!mean || !nodal || !normalize || !scale || !random || !type) return 21;
    if (!chooseFile(window, "saveScript", scriptPath) || !QFileInfo::exists(scriptPath)) return 22;

    // Deliberately change each setting so the following load must restore it.
    type->setCurrentIndex(expected.weighted ? 0 : 1);
    mean->setChecked(false);
    nodal->setChecked(false);
    normalize->setChecked(false);
    scale->setChecked(!expected.scaleLocalEfficiencyWeights);
    random->setText("1");
    for (const char* name : {"assortativity", "richClub", "betweenness"}) {
        auto* metric = window.findChild<QCheckBox*>(name);
        if (!metric) return 23;
        metric->setChecked(false);
    }
    auto* maxLevel = window.findChild<QLineEdit*>("richClubMax");
    if (!maxLevel) return 23;
    maxLevel->setText("1");
    if (!chooseFile(window, "loadScript", scriptPath) || type->currentIndex() != int(expected.weighted) ||
        !mean->isChecked() || !nodal->isChecked() || !normalize->isChecked() ||
        scale->isChecked() != expected.scaleLocalEfficiencyWeights ||
        scale->isHidden() == expected.weighted || random->text() != expected.randomNetworks ||
        window.findChild<QCheckBox*>("assortativity")->isChecked() != expected.assortativity ||
        window.findChild<QCheckBox*>("richClub")->isChecked() != expected.richClub ||
        window.findChild<QCheckBox*>("betweenness")->isChecked() != expected.betweenness ||
        maxLevel->text() != expected.richClubMax) return 23;

    if (qEnvironmentVariableIsSet("PAGANI_TEST_CLEAR_SEED_AFTER_EXPORT")) qunsetenv("PAGANI_SEED");
    std::fprintf(stderr, "Restored exported settings.\n");
    auto* log = window.findChild<QPlainTextEdit*>();
    if (!log) return 24;
    messages.dismissed = false;
    QElapsedTimer timer;
    QString step;
    QObject::connect(log, &QPlainTextEdit::textChanged, &window, [&] {
        const QString line = log->toPlainText().section('\n', -1).trimmed();
        if (!line.startsWith("==== [") && line != "All steps finished.") return;
        if (!step.isEmpty())
            std::fprintf(stderr, "Step seconds\t%.3f\t%s\n", timer.elapsed() / 1000.0,
                         step.toUtf8().constData());
        step = line.startsWith("==== [") ? line : QString();
        timer.start();
    });
    QEventLoop loop;
    QTimer poll;
    QObject::connect(&poll, &QTimer::timeout, &window, [&] {
        if (messages.dismissed) loop.quit();
    });
    poll.start(25);
    QTimer::singleShot(30 * 60 * 1000, &loop, &QEventLoop::quit);
    QTimer::singleShot(0, &window, [&] { QMetaObject::invokeMethod(&window, "run"); });
    loop.exec();
    const auto text = log->toPlainText();
    std::fputs(text.toLocal8Bit().constData(), stdout);
    return messages.dismissed && text.contains("All steps finished.") ? 0 : 25;
}

int main(int argc, char** argv) {
    QCoreApplication::setAttribute(Qt::AA_DontUseNativeDialogs);
    QApplication app(argc, argv);
    QTemporaryDir dir;
    if (!dir.isValid()) return 1;
    app.setOrganizationName("PAGANI tests");
    app.setApplicationName("weighted-bc");
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, dir.path());
    const auto args = app.arguments();
    if (args.size() == 4 && args[1] == "--local-efficiency-workflow")
        return localEfficiencyWorkflow(args[2], args[3]);
    MainWindow window;
    auto* type = window.findChild<QComboBox*>("networkType");
    auto* bc = window.findChild<QCheckBox*>("betweenness");
    auto* backend = window.findChild<QComboBox*>("bcBackend");
    if (!type || !bc || !backend) return 2;
    bc->setChecked(true);
    type->setCurrentIndex(1);
    if (!bc->isChecked() || !bc->isEnabled() || backend->isHidden() || !backend->isEnabled()) return 3;
    backend->setCurrentIndex(backend->findData("gpu"));
    type->setCurrentIndex(0);
    if (!backend->isHidden() || !bc->isChecked()) return 4;
    type->setCurrentIndex(1);
    if (backend->currentData().toString() != "gpu") return 5;
    bc->setChecked(false);
    if (backend->isEnabled()) return 6;

    pagani_gui::Settings stored;
    stored.weighted = true;
    stored.assortativity = true;
    stored.richClub = true;
    stored.randomNetworks = "7";
    stored.richClubMax = "12";
    QSettings().setValue("lastSettings", stored.toJson());
    MainWindow restored;
    auto* restoredType = restored.findChild<QComboBox*>("networkType");
    auto* assortativity = restored.findChild<QCheckBox*>("assortativity");
    auto* richClub = restored.findChild<QCheckBox*>("richClub");
    auto* rule = restored.findChild<QLabel*>("richClubRule");
    auto* level = restored.findChild<QLineEdit*>("richClubMax");
    auto* random = restored.findChild<QLineEdit*>("randomNetworks");
    if (!restoredType || !assortativity || !richClub || !rule || !level || !random) return 7;
    if (!assortativity->isChecked() || !richClub->isChecked() ||
        !assortativity->toolTip().contains("Strength") ||
        !rule->text().contains(QStringLiteral("degree ≥ k"))) return 8;
    if (!level->isEnabled() || !random->isEnabled() || level->text() != "12" || random->text() != "7")
        return 9;
    restoredType->setCurrentIndex(0);
    if (!assortativity->toolTip().contains("Degree") || !rule->text().contains("degree > k") ||
        !richClub->isChecked() || level->text() != "12") return 10;
    level->setText("2147483648");
    random->setText("-1");
    if (level->hasAcceptableInput() || random->hasAcceptableInput()) return 11;
    richClub->setChecked(false);
    if (level->isEnabled() || random->isEnabled()) return 12;
    auto* localMean = restored.findChild<QCheckBox*>("globalLocalEfficiency");
    auto* localNodal = restored.findChild<QCheckBox*>("nodalLocalEfficiency");
    auto* localRandom = restored.findChild<QCheckBox*>("normalizedLocalEfficiency");
    auto* localWeights = restored.findChild<QCheckBox*>("scaleLocalEfficiencyWeights");
    if (!localMean || !localNodal || !localRandom || !localWeights) return 13;
    if (localMean->isChecked() || localNodal->isChecked() || localRandom->isChecked() ||
        !localWeights->isHidden()) return 14;
    restoredType->setCurrentIndex(1);
    if (localWeights->isHidden() || localWeights->isEnabled()) return 15;
    localRandom->setChecked(true);
    if (!random->isEnabled() || !localWeights->isEnabled()) return 16;
    localRandom->setChecked(false);
    localNodal->setChecked(true);
    if (random->isEnabled() || !localWeights->isEnabled()) return 17;
    return 0;
}
