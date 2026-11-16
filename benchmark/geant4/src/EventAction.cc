#include "EventAction.hh"

#include <G4AnalysisManager.hh>
#include <G4Event.hh>
#include <G4EventManager.hh>
#include <G4PrimaryParticle.hh>
#include <G4PrimaryVertex.hh>
#include <G4SystemOfUnits.hh>

#include "RunAction.hh"

EventAction::EventAction(const RunConfig& config, RunAction* run)
    : config_(config), run_(run), detector_(config.setup.detector) {}

void EventAction::BeginOfEventAction(const G4Event* event) {
    const G4PrimaryParticle* primary = event->GetPrimaryVertex(0)->GetPrimary(0);
    emitted_ = primary->GetKineticEnergy();
    cos_theta_ = primary->GetMomentumDirection().z();
    deposited_ = 0.0;
    last_deflection_ = last_interaction_ = origin_ = -1;
    outside_ = 0;
    primary_hit_ = last_phot_in_detector_ = entered_ = false;
}

void EventAction::primary_interaction(int volume, const G4String& process) {
    if (volume == detector_) {
        if (!primary_hit_) {
            primary_hit_ = true;
            origin_ = last_deflection_;
        }
    } else {
        ++outside_;
        last_interaction_ = volume;
        if (process == "compt" || (process == "Rayl" && config_.physics == "full")) {
            last_deflection_ = volume;
        }
    }
    last_phot_in_detector_ = (volume == detector_ && process == "phot");
}

void EventAction::EndOfEventAction(const G4Event*) {
    auto* am = G4AnalysisManager::Instance();

    if (config_.physics == "geometry") {
        if (config_.output.empty()) return;
        am->FillNtupleDColumn(0, emitted_ / keV);
        am->FillNtupleDColumn(1, cos_theta_);
        am->FillNtupleIColumn(2, entered_);
        am->AddNtupleRow();
        return;
    }

    // ALBEDO keeps a history when the photon interacts in the crystal; in
    // full mode secondaries alone (x rays, electrons) can deposit energy.
    const bool detected = config_.physics == "albedo" ? primary_hit_ : deposited_ > 0.0;
    if (!detected) return;
    const int origin = primary_hit_ ? origin_ : last_interaction_;

    // Events drawn with /vis/drawOnlyToBeKeptEvents. Backscatter: scattered
    // outside the crystal and deposit in the backscatter peak, 150-250 keV.
    const bool backscatter = origin >= 0 && deposited_ >= 150.0 * keV && deposited_ <= 250.0 * keV;
    if (config_.keep == "detected" || (config_.keep == "backscatter" && backscatter)) {
        G4EventManager::GetEventManager()->KeepTheCurrentEvent();
    }
    if (config_.output.empty()) return;

    // missing is computed here in double: the CSV keeps 6 significant
    // digits, so a full-energy event gives 0 to round-off, not to 1e-3 keV.
    am->FillNtupleDColumn(0, deposited_ / keV);
    am->FillNtupleDColumn(1, emitted_ / keV);
    am->FillNtupleDColumn(2, (emitted_ - deposited_) / keV);
    am->FillNtupleIColumn(3, origin);
    am->FillNtupleIColumn(4, primary_hit_);
    am->FillNtupleIColumn(5, last_phot_in_detector_);
    am->FillNtupleIColumn(6, outside_);
    am->AddNtupleRow();
    run_->count_detected();
}
