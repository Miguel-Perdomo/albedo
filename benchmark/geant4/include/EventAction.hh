#pragma once

#include <G4String.hh>
#include <G4UserEventAction.hh>

#include "RunConfig.hh"

class RunAction;

// History of one event, filled by SteppingAction, written at the end.
//
// origin follows ALBEDO (cpp/transport.hpp): index of the last volume
// outside the crystal where the primary photon was deflected (compt, and
// Rayl in full mode), frozen at its first interaction in the crystal;
// -1 if it arrived without being deflected. In full mode, if the primary
// never interacts in the crystal but energy is deposited (secondaries),
// origin is the volume of its last interaction outside, of any kind.
class EventAction : public G4UserEventAction {
public:
    EventAction(const RunConfig& config, RunAction* run);
    void BeginOfEventAction(const G4Event* event) override;
    void EndOfEventAction(const G4Event* event) override;

    void add_deposit(double energy) { deposited_ += energy; }
    void primary_interaction(int volume, const G4String& process);
    void primary_entered_detector() { entered_ = true; }

private:
    const RunConfig& config_;
    RunAction* run_;
    int detector_;

    double deposited_ = 0.0;  // internal units
    double emitted_ = 0.0;
    double cos_theta_ = 0.0;
    int last_deflection_ = -1;
    int last_interaction_ = -1;
    int origin_ = -1;
    int outside_ = 0;  // interactions of the primary outside the crystal
    bool primary_hit_ = false;
    bool last_phot_in_detector_ = false;
    bool entered_ = false;
};
