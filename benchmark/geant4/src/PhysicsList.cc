#include "PhysicsList.hh"

#include <stdexcept>

#include <G4ChargedGeantino.hh>
#include <G4Electron.hh>
#include <G4Gamma.hh>
#include <G4Geantino.hh>
#include <G4Positron.hh>

PhysicsList::PhysicsList(const std::string& mode) {
    SetVerboseLevel(0);
    if (mode != "geometry") throw std::invalid_argument("unknown physics mode " + mode);
}

void PhysicsList::ConstructParticle() {
    G4Gamma::Definition();
    G4Electron::Definition();
    G4Positron::Definition();
    G4Geantino::Definition();
    G4ChargedGeantino::Definition();
    G4VModularPhysicsList::ConstructParticle();
}
