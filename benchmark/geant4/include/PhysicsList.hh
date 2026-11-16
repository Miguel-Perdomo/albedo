#pragma once

#include <string>

#include <G4VModularPhysicsList.hh>

// Physics chosen at run time by mode: geometry, albedo or full.
class PhysicsList : public G4VModularPhysicsList {
public:
    explicit PhysicsList(const std::string& mode);
    void ConstructParticle() override;
};
