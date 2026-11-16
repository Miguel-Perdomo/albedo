#include "ActionInitialization.hh"

#include "EventAction.hh"
#include "PrimaryGeneratorAction.hh"
#include "RunAction.hh"
#include "StackingAction.hh"
#include "SteppingAction.hh"

void ActionInitialization::BuildForMaster() const {
    SetUserAction(new RunAction(config_));
}

void ActionInitialization::Build() const {
    auto* run = new RunAction(config_);
    auto* event = new EventAction(config_, run);
    SetUserAction(new PrimaryGeneratorAction(config_.setup));
    SetUserAction(run);
    SetUserAction(event);
    SetUserAction(new SteppingAction(config_, event));
    if (config_.physics == "albedo") SetUserAction(new StackingAction);
}
