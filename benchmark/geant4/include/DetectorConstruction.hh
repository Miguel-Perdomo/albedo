#pragma once

#include <G4VUserDetectorConstruction.hh>

#include "SetupFile.hh"

class G4Material;
class G4VSolid;

// ALBEDO's ordered solid cylinders as non-overlapping polycones, all
// placed in the world with copy number = ALBEDO volume index.
class DetectorConstruction : public G4VUserDetectorConstruction {
public:
    explicit DetectorConstruction(const SetupFile& setup) : setup_(setup) {}
    G4VPhysicalVolume* Construct() override;

private:
    const SetupFile& setup_;

    G4Material* material(const std::string& name) const;
    G4VSolid* region_solid(std::size_t i) const;
};
