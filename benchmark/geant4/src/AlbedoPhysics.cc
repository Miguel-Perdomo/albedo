#include "AlbedoPhysics.hh"

#include <G4ComptonScattering.hh>
#include <G4Electron.hh>
#include <G4Gamma.hh>
#include <G4KleinNishinaCompton.hh>
#include <G4LivermorePhotoElectricModel.hh>
#include <G4PhotoElectricEffect.hh>
#include <G4PhysicsListHelper.hh>
#include <G4Positron.hh>

void AlbedoPhysics::ConstructParticle() {
    G4Gamma::Definition();
    G4Electron::Definition();
    G4Positron::Definition();
}

void AlbedoPhysics::ConstructProcess() {
    auto* helper = G4PhysicsListHelper::GetPhysicsListHelper();
    G4ParticleDefinition* gamma = G4Gamma::Definition();

    // Livermore (EPICS2014) cross sections, Scofield like XCOM. With
    // fluorescence off the binding energy is deposited on the spot.
    auto* phot = new G4PhotoElectricEffect;
    phot->SetEmModel(new G4LivermorePhotoElectricModel);
    helper->RegisterProcess(phot, gamma);

    auto* compt = new G4ComptonScattering;
    compt->SetEmModel(new G4KleinNishinaCompton);
    helper->RegisterProcess(compt, gamma);
}
