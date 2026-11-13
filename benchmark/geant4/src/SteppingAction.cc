#include "SteppingAction.hh"

#include <iomanip>

#include <G4Geantino.hh>
#include <G4Step.hh>
#include <G4SystemOfUnits.hh>
#include <G4VPhysicalVolume.hh>
#include <G4ios.hh>

void SteppingAction::UserSteppingAction(const G4Step* step) {
    if (step->GetTrack()->GetDefinition() != G4Geantino::Definition()) return;
    const int volume = step->GetPreStepPoint()->GetPhysicalVolume()->GetCopyNo();
    G4cout << std::setprecision(17) << "SEG " << volume << " " << step->GetStepLength() / cm << G4endl;
}
