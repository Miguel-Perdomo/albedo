#include "RunAction.hh"

#include <ctime>
#include <fstream>
#include <iomanip>

#include <G4AccumulableManager.hh>
#include <G4AnalysisManager.hh>
#include <G4Run.hh>
#include <G4Threading.hh>
#include <G4Version.hh>

RunAction::RunAction(const RunConfig& config) : config_(config) {
    G4AccumulableManager::Instance()->Register(detected_);
    if (config_.output.empty()) return;

    auto* am = G4AnalysisManager::Instance();
    am->SetDefaultFileType("csv");
    am->SetVerboseLevel(0);
    if (config_.physics == "geometry") {
        // Generator check: every primary, nothing is detected without physics.
        am->CreateNtuple("primaries", "emitted photons");
        am->CreateNtupleDColumn("emitted");
        am->CreateNtupleDColumn("cos_theta");
        am->CreateNtupleIColumn("entered");
    } else {
        am->CreateNtuple("events", "histories that deposit energy in the crystal");
        am->CreateNtupleDColumn("deposited");
        am->CreateNtupleDColumn("emitted");
        am->CreateNtupleDColumn("missing");      // emitted - deposited
        am->CreateNtupleIColumn("origin");
        am->CreateNtupleIColumn("primary_hit");
        am->CreateNtupleIColumn("last_phot");    // last primary interaction: phot in the crystal
        am->CreateNtupleIColumn("outside");      // primary interactions outside the crystal
    }
    am->FinishNtuple();
}

void RunAction::BeginOfRunAction(const G4Run*) {
    G4AccumulableManager::Instance()->Reset();
    start_ = std::chrono::steady_clock::now();
    if (!config_.output.empty()) G4AnalysisManager::Instance()->OpenFile(config_.output + "/events");
}

void RunAction::EndOfRunAction(const G4Run* run) {
    G4AccumulableManager::Instance()->Merge();
    if (config_.output.empty()) return;

    auto* am = G4AnalysisManager::Instance();
    am->Write();
    am->CloseFile();
    if (G4Threading::IsMasterThread()) {
        const std::chrono::duration<double> wall = std::chrono::steady_clock::now() - start_;
        write_metadata(run, wall.count());
    }
}

void RunAction::write_metadata(const G4Run* run, double seconds) const {
    // G4Version is "$Name: geant4-11-04-patch-03 $".
    std::string version = G4Version;
    const auto a = version.find("geant4");
    version = version.substr(a, version.find(' ', a) - a);

    const std::time_t now = std::time(nullptr);
    std::ofstream out(config_.output + "/run.txt");
    out << "engine geant4-" << config_.physics << "\n"
        << "physics " << config_.physics << "\n"
        << "geant4 " << version << "\n"
        << "setup " << config_.setup.setup << "\n"
        << "nuclide " << config_.setup.nuclide << "\n"
        << "setup_file " << config_.setup.path << "\n"
        << "histories " << run->GetNumberOfEvent() << "\n"
        << "seed " << config_.seed << "\n"
        << "threads " << config_.threads << "\n"
        << "detected " << detected_.GetValue() << "\n"
        << "wall_time_s " << std::fixed << std::setprecision(1) << seconds << "\n"
        << "date " << std::put_time(std::localtime(&now), "%Y-%m-%dT%H:%M:%S") << "\n";
}
