// Geant4 benchmark of ALBEDO: the same setup and source, read from the
// file written by export_setup.py.
//
//   albedo_g4 --setup setup_nai2x2_747E.txt --physics geometry --macro macros/geometry_check.mac
//   albedo_g4 --physics geometry --vis            (Qt window running macros/vis.mac)
//   albedo_g4 --physics albedo --histories 1e6 --seed 1 --threads 24
//             --output ../../results/geant4/NAME
//   albedo_g4 --physics albedo --cross-sections 30,50,100,200,400,662

#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <G4EmCalculator.hh>
#include <G4Gamma.hh>
#include <G4LogicalVolumeStore.hh>
#include <G4Material.hh>
#include <G4SystemOfUnits.hh>

#include <G4RunManagerFactory.hh>
#include <G4UIExecutive.hh>
#include <G4UImanager.hh>
#include <G4VisExecutive.hh>
#include <Randomize.hh>

#include "ActionInitialization.hh"
#include "DetectorConstruction.hh"
#include "PhysicsList.hh"
#include "RunConfig.hh"
#include "SetupFile.hh"

namespace {

struct Options {
    std::string setup = "setup_nai2x2_747E.txt";
    std::string physics = "albedo";
    std::string macro;
    std::string output;
    std::vector<double> cross_sections;  // keV
    std::string keep;
    long long histories = 0;
    long seed = 1;
    int threads = 1;
    bool vis = false;
};

[[noreturn]] void usage(const char* prog) {
    std::cerr << "usage: " << prog << " [--setup FILE] [--physics geometry|albedo|full]\n"
              << "       [--histories N] [--seed S] [--threads T] [--output DIR]\n"
              << "       [--macro FILE] [--vis] [--keep all|detected|backscatter]\n"
              << "       [--cross-sections E1,E2,...]\n";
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
        else if (arg == "--output") o.output = value;
        else if (arg == "--keep" && (value == "all" || value == "detected" || value == "backscatter")) o.keep = value;
        else if (arg == "--cross-sections") {
            std::istringstream list(value);
            for (std::string e; std::getline(list, e, ',');) o.cross_sections.push_back(std::stod(e));
        }
        else if (arg == "--histories") o.histories = static_cast<long long>(std::stod(value));
        else if (arg == "--seed") o.seed = std::stol(value);
        else if (arg == "--threads") o.threads = std::stoi(value);
        else usage(argv[0]);
    }
    if (o.vis && o.keep.empty()) o.keep = "all";
    return o;
}

// Linear attenuation coefficients (1/cm) of phot and compt in every
// material of the setup, from the tables used in transport ("table") and
// computed directly from the models ("model").
void print_cross_sections(const SetupFile& setup, const std::vector<double>& energies) {
    G4EmCalculator calc;
    const auto* gamma = G4Gamma::Definition();
    std::set<std::string> done;
    G4cout << "XS material energy_keV phot_table compt_table phot_model compt_model (1/cm)" << G4endl;
    for (const auto& v : setup.volumes) {
        if (v.material == "vacuum" || !done.insert(v.material).second) continue;
        const G4Material* m = G4LogicalVolumeStore::GetInstance()->GetVolume(v.name)->GetMaterial();
        for (double e : energies) {
            const double E = e * keV;
            G4cout << std::setprecision(10) << "XS " << v.material << " " << e << " "
                   << calc.GetCrossSectionPerVolume(E, gamma, "phot", m) * cm << " "
                   << calc.GetCrossSectionPerVolume(E, gamma, "compt", m) * cm << " "
                   << calc.ComputeCrossSectionPerVolume(E, gamma, "phot", m) * cm << " "
                   << calc.ComputeCrossSectionPerVolume(E, gamma, "compt", m) * cm << G4endl;
        }
    }
}

void print_physics(G4UImanager* ui) {
    ui->ApplyCommand("/process/em/printParameters");
    for (const char* particle : {"gamma", "e-"}) {
        G4cout << "\nProcesses of " << particle << ":" << G4endl;
        ui->ApplyCommand(std::string("/particle/select ") + particle);
        ui->ApplyCommand("/particle/process/dump");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const Options opt = parse(argc, argv);
    const SetupFile setup = SetupFile::read(opt.setup);
    const RunConfig config{setup, opt.physics, opt.output, opt.seed, opt.threads, opt.keep};

    // The output directory keeps a copy of the setup file it was made with.
    if (!opt.output.empty()) {
        namespace fs = std::filesystem;
        fs::create_directories(opt.output);
        fs::copy_file(opt.setup, fs::path(opt.output) / "setup.txt", fs::copy_options::overwrite_existing);
    }

    // The Qt session goes first: the vis drivers need its application object.
    int qt_argc = 1;
    G4UIExecutive* session = opt.vis ? new G4UIExecutive(qt_argc, argv) : nullptr;

    G4Random::setTheSeed(opt.seed);
    const auto type = opt.threads > 1 ? G4RunManagerType::Default : G4RunManagerType::SerialOnly;
    auto* run_manager = G4RunManagerFactory::CreateRunManager(type, opt.threads);

    run_manager->SetUserInitialization(new DetectorConstruction(setup));
    run_manager->SetUserInitialization(new PhysicsList(opt.physics));
    run_manager->SetUserInitialization(new ActionInitialization(config));

    // Visualization only when asked for or when a macro may draw;
    // production runs (no macro) never create it.
    G4VisManager* vis = nullptr;
    if (opt.vis || !opt.macro.empty()) {
        vis = new G4VisExecutive("warnings");
        vis->Initialize();
        // --keep all draws every event; the others only the kept ones.
        if (opt.keep == "detected" || opt.keep == "backscatter") {
            G4UImanager::GetUIpointer()->ApplyCommand("/vis/drawOnlyToBeKeptEvents true");
        }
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
        if (opt.physics != "geometry") print_physics(ui);
        if (opt.histories > 0) {
            ui->ApplyCommand("/run/beamOn " + std::to_string(opt.histories));
        } else if (opt.physics != "geometry") {
            ui->ApplyCommand("/run/beamOn 0");  // builds the physics tables and prints the models
        }
        if (opt.physics != "geometry") ui->ApplyCommand("/run/dumpCouples");
        if (!opt.cross_sections.empty()) print_cross_sections(setup, opt.cross_sections);
    }

    delete vis;
    delete run_manager;
    return 0;
}
