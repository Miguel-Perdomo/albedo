#pragma once

#include <vector>

#include <G4VUserPrimaryGeneratorAction.hh>

#include "SetupFile.hh"

class G4ParticleGun;

// One photon per event from the source point: isotropic direction and
// energy drawn from the emission lines, as ALBEDO's LineSampler. If the
// gun particle is set to geantino (geometry check), the direction given
// with /gun/direction is used instead.
class PrimaryGeneratorAction : public G4VUserPrimaryGeneratorAction {
public:
    explicit PrimaryGeneratorAction(const SetupFile& setup);
    ~PrimaryGeneratorAction() override;
    void GeneratePrimaries(G4Event* event) override;

private:
    const SetupFile& setup_;
    G4ParticleGun* gun_;
    std::vector<double> cdf_;
};
