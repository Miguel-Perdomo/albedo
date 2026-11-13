#include "PrimaryGeneratorAction.hh"

#include <algorithm>
#include <cmath>
#include <iomanip>

#include <G4Event.hh>
#include <G4Gamma.hh>
#include <G4Geantino.hh>
#include <G4ParticleGun.hh>
#include <G4PhysicalConstants.hh>
#include <G4SystemOfUnits.hh>
#include <G4ios.hh>
#include <Randomize.hh>

PrimaryGeneratorAction::PrimaryGeneratorAction(const SetupFile& setup)
    : setup_(setup), gun_(new G4ParticleGun(1)) {
    gun_->SetParticleDefinition(G4Gamma::Definition());
    gun_->SetParticlePosition(G4ThreeVector(setup.source[0], setup.source[1], setup.source[2]) * cm);

    double total = 0.0;
    for (const auto& l : setup.lines) total += l.intensity;
    double running = 0.0;
    for (const auto& l : setup.lines) {
        running += l.intensity;
        cdf_.push_back(running / total);
    }
    cdf_.back() = 1.0;
}

PrimaryGeneratorAction::~PrimaryGeneratorAction() { delete gun_; }

void PrimaryGeneratorAction::GeneratePrimaries(G4Event* event) {
    if (gun_->GetParticleDefinition() == G4Geantino::Definition()) {
        const G4ThreeVector d = gun_->GetParticleMomentumDirection();
        G4cout << std::setprecision(17) << "RAY " << d.x() << " " << d.y() << " " << d.z() << G4endl;
        gun_->GeneratePrimaryVertex(event);
        return;
    }

    const double u = G4UniformRand();
    const auto it = std::upper_bound(cdf_.begin(), cdf_.end(), u);
    gun_->SetParticleEnergy(setup_.lines[it - cdf_.begin()].energy * keV);

    const double cos_t = 2.0 * G4UniformRand() - 1.0;
    const double sin_t = std::sqrt(1.0 - cos_t * cos_t);
    const double phi = twopi * G4UniformRand();
    gun_->SetParticleMomentumDirection({sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t});
    gun_->GeneratePrimaryVertex(event);
}
