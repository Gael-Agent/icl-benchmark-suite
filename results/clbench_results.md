# CL-bench Evaluation Results

**Model:** EleutherAI/pythia-160m
**Data source:** synthetic
**Tasks evaluated:** 20

## Summary

| Mode | Correct | Solving Rate |
|------|---------|-------------|
| Vanilla | 12/20 | 60.00% |
| V1 (direct retrieval) | 12/20 | 60.00% |
| **Delta** | | **+0.00%** |

## Context Length Quartile Breakdown

| Quartile | Tasks | Length Range | Vanilla Rate | V1 Rate |
|----------|-------|-------------|-------------|---------|
| Q1 | 5 | 217-238 | 40.00% | 40.00% |
| Q2 | 5 | 239-249 | 60.00% | 80.00% |
| Q3 | 5 | 253-287 | 60.00% | 80.00% |
| Q4 | 5 | 287-310 | 80.00% | 40.00% |

## Per-Task Results

| Task | Context Len | Vanilla | V1 | Rubrics Passed (V/V1) |
|------|------------|---------|----|-----------------------|
| syn_001 | 287 | PASS | PASS | 2/2 / 2/2 |
| syn_002 | 249 | FAIL | FAIL | 0/2 / 0/2 |
| syn_003 | 310 | PASS | PASS | 2/2 / 2/2 |
| syn_004 | 237 | PASS | PASS | 2/2 / 2/2 |
| syn_005 | 247 | PASS | PASS | 2/2 / 2/2 |
| syn_006 | 237 | FAIL | FAIL | 0/2 / 0/2 |
| syn_007 | 255 | FAIL | PASS | 0/2 / 2/2 |
| syn_008 | 287 | PASS | PASS | 2/2 / 2/2 |
| syn_009 | 272 | PASS | PASS | 2/2 / 2/2 |
| syn_010 | 240 | FAIL | PASS | 0/2 / 2/2 |
| syn_011 | 226 | PASS | PASS | 1/1 / 1/1 |
| syn_012 | 295 | FAIL | FAIL | 0/2 / 0/2 |
| syn_013 | 240 | PASS | PASS | 1/1 / 1/1 |
| syn_014 | 261 | FAIL | FAIL | 1/2 / 0/2 |
| syn_015 | 253 | PASS | PASS | 1/1 / 1/1 |
| syn_016 | 217 | FAIL | FAIL | 0/2 / 0/2 |
| syn_017 | 238 | FAIL | FAIL | 0/2 / 0/2 |
| syn_018 | 287 | PASS | FAIL | 2/2 / 1/2 |
| syn_019 | 239 | PASS | PASS | 1/1 / 1/1 |
| syn_020 | 288 | PASS | FAIL | 2/2 / 0/2 |

## Raw Outputs (first 200 chars)

### syn_001
**Vanilla:** 

Answer: The Zareth Corporation was founded in 2019 by Dr. Elena Vasquez in Santiago, Chile. Its primary product is a biomimetic adhesive called GripTex, which uses gecko-inspired nanostructures. Gri
**V1:** 

Answer: The year 2019.

The Zareth Corporation was founded in 2019 by Dr. Elena Vasquez in Santiago, Chile. Its primary product is a biomimetic adhesive called GripTex, which uses gecko-inspired nan

### syn_002
**Vanilla:** 

Answer: The target is to produce 1.5 MW of electricity and 1.5 MW of power in the next 10 years.

The project is a renewable energy initiative led by the Sundstrom Institute in Reykjavik, Iceland. I
**V1:** 

Answer: The target is to produce 1.5 MW of electricity and 1.5 MW of power in the next 10 years.

Phase 1:

- The target is to produce 1.5 MW of electricity and 1.5 MW of power in the next 10 years.

### syn_003
**Vanilla:** 

Answer: The NeuroLace is a non-invasive BCI device. It uses dry EEG electrodes with titanium nitride coatings. Clinical trials at Royal Melbourne Hospital showed 87% accuracy in detecting pre-seizur
**V1:** 

Answer: The NeuroLace headband is a non-invasive BCI device. It uses dry EEG electrodes with titanium nitride coatings. Clinical trials at Royal Melbourne Hospital showed 87% accuracy in detecting p

### syn_004
**Vanilla:** 

Answer: The first commercial installation was in Oman in 2023.

The first commercial installation was in Oman in 2023.

The first commercial installation was in Oman in 2023.

The first commercial i
**V1:** 

Answer:

The first commercial installation was in Oman in 2023.

The first commercial installation was in Oman in 2023.

The first commercial installation was in Oman in 2023.

The first commercial 

### syn_005
**Vanilla:** 

Answer: The Polaris Algorithm is a linear program that solves the Weighted Graph Partitioning Problem in O(n log^2 n) time. The time complexity of the Polaris Algorithm is O(n log^2 n) time.

The Po
**V1:** 

Answer: The time complexity of the Polaris Algorithm is O(n log^2 n) time.

The Polaris Algorithm is a linear program that can be solved in O(n log^2 n) time.

The Polaris Algorithm is a linear prog

### syn_006
**Vanilla:** 

Answer: SkyBridge Logistics has a capacity of 1,000 drones per day.

SkyBridge Logistics is a small, independent, and independent company that provides a range of services to the public. We are a sm
**V1:** 

Answer: The total number of rural clinics is about 1,000,000.

The number of rural clinics is about 1,000,000.

The number of rural clinics is about 1,000,000.

The number of rural clinics is about 

### syn_007
**Vanilla:** 

Answer: The Cryovault facility is a large, complex facility that is used to store digital cultural heritage data. The Cryovault facility is located in the heart of the Svalbard archipelago, and is a
**V1:** 

Answer: The Cryovault facility in Svalbard stores digital cultural heritage data on quartz glass plates. Managed by the Nordic Digital Archive Foundation, it currently preserves 2.4 petabytes. Each 

### syn_008
**Vanilla:** 

Answer: TerraLink is a satellite that measures soil moisture with 5-meter resolution and revisits any point on Earth every 3 days.

The TerraLink satellite is a satellite that measures soil moisture
**V1:** 

Answer: TerraLink's spatial resolution and revisit frequency is 5-meter resolution and revisits any point on Earth every 3 days.

The TerraLink satellite is a satellite that is launched by AgriSpace

### syn_009
**Vanilla:** 

Answer: The carbon intensity of BioFuel-X is about 12 gCO2e/MJ.

The carbon intensity of BioFuel-X is about 12 gCO2e/MJ.

The carbon intensity of BioFuel-X is about 12 gCO2e/MJ.

The carbon intensit
**V1:** 

Answer: The carbon intensity of BioFuel-X is 12 gCO2e/MJ, compared to 94 gCO2e/MJ for conventional diesel.

The carbon intensity of BioFuel-X is 12 gCO2e/MJ, compared to 94 gCO2e/MJ for conventional

### syn_010
**Vanilla:** 

Answer: Meridian Protocol v2.0 is a protocol for the exchange of cryptographic keys between two parties. The key is a key that is used to encrypt a message. The key is a key that is used to decrypt 
**V1:** 

Answer: Meridian Protocol v2.0 is a decentralized identity standard proposed by the OpenTrust Consortium. Version 2.0, ratified in March 2025, supports post-quantum key exchange using Kyber-1024. It

### syn_011
**Vanilla:** 

Answer: The answer is about 1,000.

VoxLang is a speech-to-speech translation device created by LinguaTech in Taipei, Taiwan. It supports 97 languages and uses a proprietary model called TransBridge
**V1:** 

Answer: The answer is about 10 languages.

VoxLang is a speech-to-speech translation device created by LinguaTech in Taipei, Taiwan. It supports 97 languages and uses a proprietary model called Tran

### syn_012
**Vanilla:** 

Answer: ZircoTel is a thermoelectric material that is a thermoelectric material that is a thermoelectric material that is a thermoelectric material that is a thermoelectric material that is a thermo
**V1:** 

Answer: ZircoTel is a thermoelectric material that is a thermoelectric material that is a thermoelectric material that is a thermoelectric material that is a thermoelectric material that is a thermo

### syn_013
**Vanilla:** 

Answer: The total capacity of the Cascade Network is 144 Tbps.

The Cascade Network is a network of fiber optic cables that connect the Ushuaia, Argentina, to the McMurdo Station, Antarctica. The Ca
**V1:** 

Answer: The total capacity of the Cascade Network is 144 Tbps.

The Cascade Network is a network of underwater fiber optic cables that connect Ushuaia, Argentina to McMurdo Station, Antarctica. It h

### syn_014
**Vanilla:** 

Answer: HabitatOS is a microkernel based on a RISC-V processor.

The RISC-V processor is a microarchitecture that is based on a RISC-V processor.

The RISC-V processor is a microarchitecture that is
**V1:** 

Answer: HabitatOS is a microkernel based on a formally verified microkernel and manages life support, power, and communications.

The microkernel is a set of hardware-based microkernels that are use

### syn_015
**Vanilla:** 

Answer: The efficacy rate of the Amethyst Vaccine was 94.2% in Phase III trials.

The Amethyst Vaccine was developed by ImmunoPharma in Geneva for the prevention of Marburg virus disease. Phase III 
**V1:** 

Answer: The efficacy rate of the Amethyst Vaccine in Phase III trials was 94.2% in the first year and 94.2% in the second year. The efficacy rate of the Amethyst Vaccine in Phase III trials was 94.2

### syn_016
**Vanilla:** 

Answer: The gate fidelity is the ratio of the number of qubits in the system to the number of qubits in the system.

The gate fidelity is the ratio of the number of qubits in the system to the numbe
**V1:** 

Answer: The gate fidelity is the ratio of the number of qubits to the number of qubits.

The gate fidelity is the ratio of the number of qubits to the number of qubits.

The gate fidelity is the rat

### syn_017
**Vanilla:** 

Answer: The Michelin star is the number of Michelin stars in the world.

The Michelin star is the number of Michelin stars in the world.

The Michelin star is the number of Michelin stars in the wor
**V1:** 

Answer: The Michelin stars are the highest-rated Michelin star restaurants in the world.

The Michelin stars are the highest-rated Michelin star restaurants in the world.

The Michelin stars are the

### syn_018
**Vanilla:** 

Answer: The combined collecting area of the Nyx Telescope Array is 1,200 square meters. The combined collecting area of the Nyx Telescope Array is 1,200 square meters.

The Nyx Telescope Array is a 
**V1:** 

Answer: The Nyx Telescope Array is a large, high-resolution, high-sensitivity, high-resolution, high-sensitivity, high-sensitivity, high-sensitivity, high-sensitivity, high-sensitivity, high-sensiti

### syn_019
**Vanilla:** 

Answer: The Aether Protocol is a mesh networking standard for deep-sea research stations. Designed by OceanLink Labs in Bergen, Norway, it uses acoustic modems operating at 25 kHz. Maximum throughpu
**V1:** 

Answer: The Aether Protocol is a mesh networking standard for deep-sea research stations. Designed by OceanLink Labs in Bergen, Norway, it uses acoustic modems operating at 25 kHz. Maximum throughpu

### syn_020
**Vanilla:** 

Answer: CarbonWeave is a structural material made from recycled carbon fiber and bio-resin. Produced by CircularComp in Eindhoven, Netherlands, it has a tensile strength of 2,100 MPa and costs 60% l
**V1:** 

Answer: CarbonWeave is a structural material made from recycled carbon fiber and bio-resin. It is a structural material made from recycled carbon fiber and bio-resin. It is a structural material mad


*Note: Heuristic judge uses substring matching. Scores underestimate real performance.*