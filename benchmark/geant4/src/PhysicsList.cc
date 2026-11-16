#include "PhysicsList.hh"

#include <stdexcept>

#include <G4ChargedGeantino.hh>
#include <G4Electron.hh>
#include <G4EmParameters.hh>
#include <G4EmStandardPhysics_option4.hh>
#include <G4Gamma.hh>
#include <G4Geantino.hh>
#include <G4Positron.hh>
#include <G4SystemOfUnits.hh>

#include "AlbedoPhysics.hh"

// geometry: transportation only (geantinos, generator check).
// albedo:   ALBEDO's physics (AlbedoPhysics), no atomic relaxation.
// full:     G4EmStandardPhysics_option4 with fluorescence, Rayleigh and
//           electron transport; production cuts 0.1 mm everywhere.
PhysicsList::PhysicsList(const std::string& mode) {
    SetVerboseLevel(0);
    if (mode == "geometry") return;

    if (mode == "albedo") {
        RegisterPhysics(new AlbedoPhysics);
    } else if (mode == "full") {
        RegisterPhysics(new G4EmStandardPhysics_option4);
        SetDefaultCutValue(0.1 * mm);
    } else {
        throw std::invalid_argument("unknown physics mode " + mode);
    }

    // After the constructor above, which sets its own defaults.
    auto* em = G4EmParameters::Instance();
    em->SetFluo(mode == "full");
    em->SetAuger(false);
    em->SetPixe(false);
    // Plain phot/compt/Rayl processes instead of one gamma "general
    // process", so each step reports which interaction took place.
    em->SetGeneralProcessActive(false);
}

void PhysicsList::ConstructParticle() {
    G4Gamma::Definition();
    G4Electron::Definition();
    G4Positron::Definition();
    G4Geantino::Definition();
    G4ChargedGeantino::Definition();
    G4VModularPhysicsList::ConstructParticle();
}
