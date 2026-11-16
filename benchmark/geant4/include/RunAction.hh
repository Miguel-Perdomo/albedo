#pragma once

#include <chrono>

#include <G4Accumulable.hh>
#include <G4UserRunAction.hh>

#include "RunConfig.hh"

// Books the ntuple (one CSV per thread) and, on the master, writes
// run.txt with the run metadata.
class RunAction : public G4UserRunAction {
public:
    explicit RunAction(const RunConfig& config);
    void BeginOfRunAction(const G4Run* run) override;
    void EndOfRunAction(const G4Run* run) override;

    void count_detected() { detected_ += 1; }

private:
    const RunConfig& config_;
    G4Accumulable<long long> detected_{"detected", 0};
    std::chrono::steady_clock::time_point start_;

    void write_metadata(const G4Run* run, double seconds) const;
};
