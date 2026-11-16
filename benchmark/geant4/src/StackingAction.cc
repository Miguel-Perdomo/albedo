#include "StackingAction.hh"

#include <G4Electron.hh>
#include <G4Positron.hh>
#include <G4Track.hh>

G4ClassificationOfNewTrack StackingAction::ClassifyNewTrack(const G4Track* track) {
    const auto* p = track->GetDefinition();
    if (p == G4Electron::Definition() || p == G4Positron::Definition()) return fKill;
    return fUrgent;
}
