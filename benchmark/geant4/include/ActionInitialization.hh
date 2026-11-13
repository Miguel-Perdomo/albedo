#pragma once

#include <G4VUserActionInitialization.hh>

#include "SetupFile.hh"

class ActionInitialization : public G4VUserActionInitialization {
public:
    explicit ActionInitialization(const SetupFile& setup) : setup_(setup) {}
    void Build() const override;

private:
    const SetupFile& setup_;
};
