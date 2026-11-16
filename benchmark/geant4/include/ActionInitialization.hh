#pragma once

#include <G4VUserActionInitialization.hh>

#include "RunConfig.hh"

class ActionInitialization : public G4VUserActionInitialization {
public:
    explicit ActionInitialization(const RunConfig& config) : config_(config) {}
    void BuildForMaster() const override;
    void Build() const override;

private:
    const RunConfig& config_;
};
