#pragma once

#include <string>

#include <G4VModularPhysicsList.hh>

// Particles and transportation; the electromagnetic physics of each mode
// is added in the constructor.
class PhysicsList : public G4VModularPhysicsList {
public:
    explicit PhysicsList(const std::string& mode);
    void ConstructParticle() override;
};
