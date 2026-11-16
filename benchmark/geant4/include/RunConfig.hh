#pragma once

#include <string>

#include "SetupFile.hh"

// Options of one execution, shared by all user actions.
struct RunConfig {
    const SetupFile& setup;
    std::string physics;  // geometry, albedo or full
    std::string output;   // directory for the CSV files and run.txt; empty = no output
    long seed;
    int threads;
    std::string keep;     // events drawn: "" (no vis), all, detected or backscatter
};
