// Geant4 benchmark of ALBEDO: the same setup and source, read from the
// file written by export_setup.py.
//
//   albedo_g4 --setup setup_nai2x2_747E.txt --physics geometry --macro macros/geometry_check.mac
//   albedo_g4 --physics geometry --vis            (Qt window running macros/vis.mac)

#include <cstdlib>
#include <iostream>
#include <string>

#include <G4RunManagerFactory.hh>
#include <G4UIExecutive.hh>
#include <G4UImanager.hh>
#include <G4VisExecutive.hh>
#include <Randomize.hh>

#include "ActionInitialization.hh"
#include "DetectorConstruction.hh"
#include "PhysicsList.hh"
#include "SetupFile.hh"

namespace {

struct Options {
    std::string setup = "setup_nai2x2_747E.txt";
    std::string physics = "albedo";
    std::string macro;
    long long histories = 0;
    long seed = 1;
    int threads = 1;
    bool vis = false;
};

[[noreturn]] void usage(const char* prog) {
    std::cerr << "usage: " << prog << " [--setup FILE] [--physics geometry|albedo|full]\n"
              << "       [--histories N] [--seed S] [--threads T] [--macro FILE] [--vis]\n";
    std::exit(2);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--vis") {
            o.vis = true;
            continue;
        }
        if (i + 1 >= argc) usage(argv[0]);
        const std::string value = argv[++i];
        if (arg == "--setup") o.setup = value;
        else if (arg == "--physics") o.physics = value;
        else if (arg == "--macro") o.macro = value;
        else if (arg == "--histories") o.histories = static_cast<long long>(std::stod(value));
        else if (arg == "--seed") o.seed = std::stol(value);
        else if (arg == "--threads") o.threads = std::stoi(value);
        else usage(argv[0]);
    }
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    const SetupFile setup = SetupFile::read(opt.setup);

    // The Qt session goes first: the vis drivers need its application object.
    int qt_argc = 1;
    G4UIExecutive* session = opt.vis ? new G4UIExecutive(qt_argc, argv) : nullptr;

    G4Random::setTheSeed(opt.seed);
    const auto type = opt.threads > 1 ? G4RunManagerType::Default : G4RunManagerType::SerialOnly;
    auto* run_manager = G4RunManagerFactory::CreateRunManager(type, opt.threads);

    run_manager->SetUserInitialization(new DetectorConstruction(setup));
    run_manager->SetUserInitialization(new PhysicsList(opt.physics));
    run_manager->SetUserInitialization(new ActionInitialization(setup));

    // Visualization only when asked for or when a macro may draw;
    // production runs (no macro) never create it.
    G4VisManager* vis = nullptr;
    if (opt.vis || !opt.macro.empty()) {
        vis = new G4VisExecutive("warnings");
        vis->Initialize();
    }

    auto* ui = G4UImanager::GetUIpointer();
    if (session) {
        ui->ApplyCommand("/control/execute " + (opt.macro.empty() ? std::string("macros/vis.mac") : opt.macro));
        session->SessionStart();
        delete session;
    } else if (!opt.macro.empty()) {
        ui->ApplyCommand("/control/execute " + opt.macro);
    } else {
        ui->ApplyCommand("/run/initialize");
        ui->ApplyCommand("/run/beamOn " + std::to_string(opt.histories));
    }

    delete vis;
    delete run_manager;
    return 0;
}
