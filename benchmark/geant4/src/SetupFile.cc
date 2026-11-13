#include "SetupFile.hh"

#include <fstream>
#include <sstream>
#include <stdexcept>

SetupFile SetupFile::read(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open setup file " + path);

    SetupFile s;
    s.path = path;
    std::string raw;
    int lineno = 0;
    while (std::getline(in, raw)) {
        ++lineno;
        const auto hash = raw.find('#');
        std::istringstream line(raw.substr(0, hash));
        std::string key;
        if (!(line >> key)) continue;

        bool ok = true;
        if (key == "setup") {
            ok = static_cast<bool>(line >> s.setup);
        } else if (key == "nuclide") {
            ok = static_cast<bool>(line >> s.nuclide);
        } else if (key == "volume") {
            int index;
            Cylinder c;
            ok = static_cast<bool>(line >> index >> c.name >> c.material >> c.radius >> c.z_min >> c.z_max);
            if (ok && index != static_cast<int>(s.volumes.size())) {
                throw std::runtime_error(path + ": volumes out of order at line " + std::to_string(lineno));
            }
            if (ok) s.volumes.push_back(c);
        } else if (key == "detector") {
            ok = static_cast<bool>(line >> s.detector);
        } else if (key == "material") {
            std::string name;
            double rho;
            ok = static_cast<bool>(line >> name >> rho);
            if (ok) s.density[name] = rho;
        } else if (key == "source") {
            ok = static_cast<bool>(line >> s.source[0] >> s.source[1] >> s.source[2]);
        } else if (key == "line") {
            EmissionLine l;
            ok = static_cast<bool>(line >> l.energy >> l.intensity);
            if (ok) s.lines.push_back(l);
        } else if (key == "photons_per_decay") {
            ok = static_cast<bool>(line >> s.photons_per_decay);
        } else if (key == "energy_cut") {
            ok = static_cast<bool>(line >> s.energy_cut);
        } else {
            throw std::runtime_error(path + ": unknown key '" + key + "' at line " + std::to_string(lineno));
        }
        if (!ok) throw std::runtime_error(path + ": bad record at line " + std::to_string(lineno));
    }

    if (s.volumes.empty() || s.lines.empty()) throw std::runtime_error(path + ": no volumes or no lines");
    if (s.detector < 0 || s.detector >= static_cast<int>(s.volumes.size())) {
        throw std::runtime_error(path + ": detector index out of range");
    }
    for (const auto& v : s.volumes) {
        if (v.material != "vacuum" && !s.density.count(v.material)) {
            throw std::runtime_error(path + ": no density for material " + v.material);
        }
    }
    return s;
}
