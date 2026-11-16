#pragma once

#include <G4UserSteppingAction.hh>

#include "RunConfig.hh"

class EventAction;

// Energy deposited in the crystal and interactions of the primary photon
// (track 1). Geantinos are only printed, as "SEG <volume> <length cm>",
// for the geometry check; the volume is the copy number, -1 for the world.
//
// Albedo mode, as cpp/transport.hpp: electrons are not transported, their
// kinetic energy counts where they are created (they are killed by
// StackingAction), and a photon below the energy cut is absorbed on the spot.
class SteppingAction : public G4UserSteppingAction {
public:
    SteppingAction(const RunConfig& config, EventAction* event);
    void UserSteppingAction(const G4Step* step) override;

private:
    EventAction* event_;
    int detector_;
    bool albedo_;
    double energy_cut_;
};
