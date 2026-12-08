#include "DetectorConstruction.hh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <G4Box.hh>
#include <G4LogicalVolume.hh>
#include <G4Material.hh>
#include <G4NistManager.hh>
#include <G4PVPlacement.hh>
#include <G4Polycone.hh>
#include <G4SystemOfUnits.hh>
#include <G4ios.hh>

namespace {

// ALBEDO material name -> Geant4 NIST material.
const std::map<std::string, std::string> kNistName = {
    {"NaI", "G4_SODIUM_IODIDE"}, {"CsI", "G4_CESIUM_IODIDE"},
    {"Cu", "G4_Cu"}, {"Sn", "G4_Sn"}, {"Pb", "G4_Pb"},
    // Detector housing (setups written by housing.py, not by ALBEDO).
    {"MgO", "G4_MAGNESIUM_OXIDE"}, {"Al", "G4_Al"}, {"Pyrex", "G4_Pyrex_Glass"},
};

constexpr double kMaxDensityMismatch = 0.05;

struct Slab {
    double z_lo, z_hi, r_in;
};

}  // namespace

G4Material* DetectorConstruction::material(const std::string& name) const {
    auto* nist = G4NistManager::Instance();
    if (name == "vacuum") return nist->FindOrBuildMaterial("G4_Galactic");

    const auto it = kNistName.find(name);
    if (it == kNistName.end()) throw std::runtime_error("no NIST material for " + name);
    G4Material* m = nist->FindOrBuildMaterial(it->second);

    const double albedo = setup_.density.at(name);
    const double geant4 = m->GetDensity() / (g / cm3);
    const double diff = geant4 / albedo - 1.0;
    G4cout << "material " << name << ": " << it->second << "  density G4 " << geant4
           << "  ALBEDO " << albedo << "  diff " << 100.0 * diff << " %";
    if (std::abs(diff) > kMaxDensityMismatch) {
        m = nist->BuildMaterialWithNewDensity(it->second + "_ALBEDO", it->second, albedo * g / cm3);
        G4cout << "  -> rebuilt with the ALBEDO density";
    }
    G4cout << G4endl;
    return m;
}

// Region of cylinder i not claimed by cylinders 0..i-1. All cylinders
// are solid and on the z axis, so in a z slab the earlier ones remove a
// disk of radius max(r_j) and what is left is one annulus [r_in, R_i]:
// the region is exactly a polycone, with repeated z planes at steps.
G4VSolid* DetectorConstruction::region_solid(std::size_t i) const {
    const Cylinder& c = setup_.volumes[i];

    std::vector<double> z = {c.z_min, c.z_max};
    for (std::size_t j = 0; j < i; ++j) {
        for (double zj : {setup_.volumes[j].z_min, setup_.volumes[j].z_max}) {
            if (zj > c.z_min && zj < c.z_max) z.push_back(zj);
        }
    }
    std::sort(z.begin(), z.end());
    z.erase(std::unique(z.begin(), z.end()), z.end());

    std::vector<Slab> slabs;
    for (std::size_t k = 0; k + 1 < z.size(); ++k) {
        double r_in = 0.0;
        for (std::size_t j = 0; j < i; ++j) {
            const Cylinder& e = setup_.volumes[j];
            if (e.z_min <= z[k] && e.z_max >= z[k + 1]) r_in = std::max(r_in, e.radius);
        }
        slabs.push_back({z[k], z[k + 1], r_in});
    }

    // Drop empty slabs at the ends; an empty slab in between would split
    // the region in two pieces, which this builder does not handle.
    auto empty = [&](const Slab& s) { return s.r_in >= c.radius; };
    while (!slabs.empty() && empty(slabs.front())) slabs.erase(slabs.begin());
    while (!slabs.empty() && empty(slabs.back())) slabs.pop_back();
    if (slabs.empty()) throw std::runtime_error("volume " + c.name + " is fully hidden");
    for (const auto& s : slabs) {
        if (empty(s)) throw std::runtime_error("volume " + c.name + " splits in two pieces");
    }

    // Merge neighbours with the same inner radius.
    std::vector<Slab> merged = {slabs.front()};
    for (std::size_t k = 1; k < slabs.size(); ++k) {
        if (slabs[k].r_in == merged.back().r_in) {
            merged.back().z_hi = slabs[k].z_hi;
        } else {
            merged.push_back(slabs[k]);
        }
    }

    std::vector<double> zp, rin, rout;
    G4cout << "volume " << i << " " << c.name << ":";
    for (const auto& s : merged) {
        for (double zz : {s.z_lo, s.z_hi}) {
            zp.push_back(zz * cm);
            rin.push_back(s.r_in * cm);
            rout.push_back(c.radius * cm);
        }
        G4cout << "  z [" << s.z_lo << ", " << s.z_hi << "] r [" << s.r_in << ", " << c.radius << "]";
    }
    G4cout << G4endl;

    return new G4Polycone(c.name, 0.0, 360.0 * deg, static_cast<int>(zp.size()),
                          zp.data(), rin.data(), rout.data());
}

G4VPhysicalVolume* DetectorConstruction::Construct() {
    double r_max = 0.0, z_abs = 0.0;
    for (const auto& v : setup_.volumes) {
        r_max = std::max(r_max, v.radius);
        z_abs = std::max({z_abs, std::abs(v.z_min), std::abs(v.z_max)});
    }
    const double margin = 10.0;
    auto* world_solid = new G4Box("World", (r_max + margin) * cm, (r_max + margin) * cm,
                                  (z_abs + margin) * cm);
    auto* world_lv = new G4LogicalVolume(world_solid, material("vacuum"), "World");
    auto* world = new G4PVPlacement(nullptr, {}, world_lv, "World", nullptr, false, -1);

    std::map<std::string, G4Material*> materials;
    for (std::size_t i = 0; i < setup_.volumes.size(); ++i) {
        const Cylinder& c = setup_.volumes[i];
        if (!materials.count(c.material)) materials[c.material] = material(c.material);
        auto* lv = new G4LogicalVolume(region_solid(i), materials[c.material], c.name);
        new G4PVPlacement(nullptr, {}, lv, c.name, world_lv, false, static_cast<int>(i));
    }
    return world;
}
