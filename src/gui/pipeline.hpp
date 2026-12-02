// PAGANI GUI - analysis settings, command generation and script I/O.
// Independent of the widgets so it can be unit tested.
#pragma once

#include <QString>
#include <QStringList>
#include <QVector>

namespace pagani_gui {

inline constexpr int kMaxRandomNetworks = 100000;

struct Settings {
    // inputs
    QString workingDir;     // folder with the 4D images (and the network sub-folders)
    QString maskFile;
    QString maskThreshold = "0.2";
    bool weighted = false;

    // network construction
    bool construct = false;
    bool highResolution = false;   // CUCorMatHr (PAGANI 2.0 option)
    bool sparsityThreshold = false;  // false: correlation threshold
    QString thresholds;            // one or more values separated by spaces
    bool groupNetwork = false;     // standard construction only
    bool fisherAverage = false;
    bool saveCorMatrix = false;    // standard construction only

    // global metrics
    bool globalEfficiency = false;
    bool globalLp = false;
    bool sparseWeightedPaths = false;
    bool globalCp = false;
    bool globalLocalEfficiency = false;
    bool normalizedLocalEfficiency = false;
    bool scaleLocalEfficiencyWeights = false;
    bool gamma = false;
    bool lambda = false;
    bool sigma = false;
    bool modularity = false;
    bool assortativity = false;
    bool richClub = false;
    QString richClubMax;           // empty uses each network's maximum degree
    int modularityAlgorithm = 0;   // 0 Louvain, 1 Newman (GPU), 2 Newman (CPU)
    int cpType = 2;                // weighted Cp: 1 Barrat, 2 Onnela
    QString randomNetworks = "10";

    // nodal metrics
    bool nodalEfficiency = false;
    bool nodalLocalEfficiency = false;
    bool betweenness = false;
    QString bcBackend = "auto";  // auto, cpu, gpu or calibrate
    int bcThreads = 0;           // 0 uses PAGANI_THREADS or, if unset, at most 32 threads
    bool nodalCp = false;
    bool degree = false;
    bool eigenvector = false;
    bool participation = false;

    QString toJson() const;
    static bool fromJson(const QString& json, Settings& out);
};

struct Command {
    QString title;      // short description for the log
    QString program;    // absolute path of the executable
    QStringList args;
};

// Directory that contains exefiles\ and exefiles_weighted\ (the GUI folder).
QString toolDirectory(const QString& appDir, bool weighted);
QString toolPath(const QString& appDir, bool weighted, const QString& name);
// Folder holding the .csr networks for the current settings.
QString networkDirectory(const Settings& s);
QString denseMatrixEstimate(const QString& weightedDirectory);
bool exportNetworkSummary(const Settings& s, const QString& destination, QString& message);

// Validate settings; returns an empty list when everything is fine.
QStringList validate(const Settings& s);

// Commands to run, in order.
QVector<Command> buildCommands(const Settings& s, const QString& appDir);

// True when any selected metric analyses random networks.
bool usesRandomNetworks(const Settings& s);

// A new seed for the random networks of one run (decimal, for PAGANI_SEED).
// All tools of a run use this seed to generate the same random networks.
QString newRandomSeed();

// Windows batch script with the commands (and the settings embedded as a
// comment so that the GUI can restore them exactly).  With a non-empty
// `seed`, the script sets PAGANI_SEED to it (unless it is already set), so
// re-running the script reproduces the random networks.
QString buildScript(const Settings& s, const QString& appDir, const QString& seed = QString(),
                    const QString& relativeToScript = QString());
bool isPortableScript(const QByteArray& bytes);

// Restore settings from a script written by PAGANI 2.1, or reconstruct them
// from the commands of a PAGANI 1.x/2.0 script.  Returns false and a message
// when the script cannot be interpreted.
bool parseScript(const QString& text, Settings& out, QString* message, const QString& scriptPath = QString());

// Split a command line honouring double quotes.
QStringList splitCommandLine(const QString& line);

}  // namespace pagani_gui
