#include "SteppingAction.hh"

#include <iomanip>

#include <G4Electron.hh>
#include <G4Gamma.hh>
#include <G4Geantino.hh>
#include <G4Positron.hh>
#include <G4Step.hh>
#include <G4SystemOfUnits.hh>
#include <G4VPhysicalVolume.hh>
#include <G4VProcess.hh>
#include <G4ios.hh>

#include "EventAction.hh"

SteppingAction::SteppingAction(const RunConfig& config, EventAction* event)
    : event_(event),
      detector_(config.setup.detector),
      albedo_(config.physics == "albedo"),
      energy_cut_(config.setup.energy_cut * keV) {}

void SteppingAction::UserSteppingAction(const G4Step* step) {
    G4Track* track = step->GetTrack();
    const G4StepPoint* pre = step->GetPreStepPoint();
    const G4StepPoint* post = step->GetPostStepPoint();
    const int volume = pre->GetPhysicalVolume()->GetCopyNo();

    if (track->GetDefinition() == G4Geantino::Definition()) {
        G4cout << std::setprecision(17) << "SEG " << volume << " " << step->GetStepLength() / cm << G4endl;
        return;
    }

    const bool in_detector = (volume == detector_);
    if (in_detector) {
        event_->add_deposit(step->GetTotalEnergyDeposit());
        if (albedo_) {
            for (const G4Track* s : *step->GetSecondaryInCurrentStep()) {
                const auto* p = s->GetDefinition();
                if (p == G4Electron::Definition() || p == G4Positron::Definition()) {
                    event_->add_deposit(s->GetKineticEnergy());
                }
            }
        }
    }

    if (track->GetTrackID() == 1) {
        if (post->GetStepStatus() == fGeomBoundary) {
            const auto* next = post->GetPhysicalVolume();
            if (next && next->GetCopyNo() == detector_) event_->primary_entered_detector();
        } else if (post->GetStepStatus() == fPostStepDoItProc) {
            event_->primary_interaction(volume, post->GetProcessDefinedStep()->GetProcessName());
        }
    }

    if (albedo_ && track->GetDefinition() == G4Gamma::Definition() && track->GetTrackStatus() == fAlive) {
        const double energy = track->GetKineticEnergy();
        if (energy > 0.0 && energy < energy_cut_) {
            if (in_detector) event_->add_deposit(energy);
            track->SetTrackStatus(fStopAndKill);
        }
    }
}
