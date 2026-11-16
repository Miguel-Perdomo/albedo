#pragma once

#include <G4VPhysicsConstructor.hh>

// The physics of ALBEDO: photons undergo photoelectric absorption and
// Compton scattering on free electrons (Klein-Nishina) only. Electrons
// get no processes; StackingAction kills them where they are created.
class AlbedoPhysics : public G4VPhysicsConstructor {
public:
    AlbedoPhysics() : G4VPhysicsConstructor("albedo") {}
    void ConstructParticle() override;
    void ConstructProcess() override;
};
