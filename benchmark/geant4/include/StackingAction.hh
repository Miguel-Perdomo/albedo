#pragma once

#include <G4UserStackingAction.hh>

// Albedo mode: electrons and positrons are killed when created; their
// energy has already been counted by SteppingAction.
class StackingAction : public G4UserStackingAction {
public:
    G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* track) override;
};
