#pragma once

#include <G4UserSteppingAction.hh>

// Geometry check: prints every geantino step as "SEG <volume> <length cm>",
// with the ALBEDO volume index (copy number; -1 for the world).
class SteppingAction : public G4UserSteppingAction {
public:
    void UserSteppingAction(const G4Step* step) override;
};
