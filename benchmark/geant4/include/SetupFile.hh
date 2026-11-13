#pragma once

#include <map>
#include <string>
#include <vector>

// Problem definition exported from ALBEDO by export_setup.py.
// Lengths in cm, energies in keV, densities in g/cm3.
struct Cylinder {
    std::string name;
    std::string material;  // "vacuum" for empty volumes
    double radius;
    double z_min;
    double z_max;
};

struct EmissionLine {
    double energy;
    double intensity;  // photons per 100 decays
};

struct SetupFile {
    std::string path;
    std::string setup;
    std::string nuclide;
    std::vector<Cylinder> volumes;  // ALBEDO priority order
    int detector = -1;
    std::map<std::string, double> density;
    double source[3] = {0.0, 0.0, 0.0};
    std::vector<EmissionLine> lines;
    double photons_per_decay = 0.0;
    double energy_cut = 0.0;

    static SetupFile read(const std::string& path);
};
