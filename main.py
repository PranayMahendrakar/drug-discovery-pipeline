#!/usr/bin/env python3
"""
Automated Drug Discovery Pipeline
Author: Pranay M.

AI-powered drug discovery system combining Llama with molecular modeling
to identify, design, and validate potential pharmaceutical compounds.
"""

import ollama
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.prompt import Prompt
import json
import sys

console = Console()

BANNER = """
╔═══════════════════════════════════════════════════════════════════════════════╗
║                    💊 AUTOMATED DRUG DISCOVERY PIPELINE 💊                      ║
║                         AI-Powered Pharmaceutical Research                      ║
║                              Author: Pranay M.                                  ║
╚═══════════════════════════════════════════════════════════════════════════════╝
"""

MODULES = {
    "1": ("Target Identification", "target_identification", "Identify and validate drug targets"),
    "2": ("Molecular Structure Analyzer", "molecular_analyzer", "Analyze molecular structures and properties"),
    "3": ("Drug-Target Interaction Predictor", "interaction_predictor", "Predict drug-target binding interactions"),
    "4": ("Lead Compound Generator", "lead_generator", "Generate novel lead compounds"),
    "5": ("ADMET Predictor", "admet_predictor", "Predict absorption, distribution, metabolism, excretion, toxicity"),
    "6": ("Drug Repurposing Engine", "repurposing_engine", "Identify new uses for existing drugs"),
    "7": ("Clinical Trial Designer", "trial_designer", "Design clinical trial protocols"),
    "8": ("Safety Profile Analyzer", "safety_analyzer", "Analyze drug safety and side effects"),
    "9": ("Formulation Optimizer", "formulation_optimizer", "Optimize drug formulations"),
    "10": ("Discovery Pipeline Manager", "pipeline_manager", "Manage end-to-end drug discovery pipeline")
}

SYSTEM_PROMPTS = {
    "target_identification": """You are an expert pharmaceutical scientist specializing in drug target identification and validation.

Your expertise includes:
- Disease pathway analysis
- Target druggability assessment
- Genetic association studies
- Protein function analysis
- Target validation strategies

For each target identification request, provide:
1. **Disease Overview**: Pathophysiology and current treatments
2. **Potential Targets**: Ranked list of druggable targets
3. **Target Characteristics**:
   - Protein family and function
   - Expression profile
   - Druggability score (1-10)
   - Selectivity considerations
4. **Validation Strategy**: Experimental approaches
5. **Competitive Landscape**: Existing drugs targeting similar pathways
6. **Risk Assessment**: Technical and biological risks

Always cite current scientific understanding and note limitations.""",

    "molecular_analyzer": """You are an expert computational chemist specializing in molecular structure analysis.

Your expertise includes:
- SMILES notation interpretation
- Molecular property calculation
- Structure-activity relationships
- Pharmacophore analysis
- Lipinski's Rule of Five assessment

For each molecular analysis, provide:
1. **Structural Analysis**:
   - Molecular formula and weight
   - Functional groups
   - Stereochemistry
   - Ring systems
2. **Physicochemical Properties**:
   - LogP (lipophilicity)
   - TPSA (topological polar surface area)
   - H-bond donors/acceptors
   - Rotatable bonds
3. **Drug-likeness Assessment**:
   - Lipinski's Rule of Five
   - Veber's rules
   - Lead-likeness criteria
4. **SAR Insights**: Structure-activity relationship predictions
5. **Optimization Suggestions**: Structural modifications to improve properties""",

    "interaction_predictor": """You are an expert in drug-target interactions and molecular docking.

Your expertise includes:
- Binding site analysis
- Molecular docking predictions
- Binding affinity estimation
- Interaction fingerprints
- Selectivity profiling

For each interaction prediction, provide:
1. **Binding Site Analysis**:
   - Active site characteristics
   - Key residues
   - Pocket properties
2. **Interaction Prediction**:
   - Binding mode
   - Key interactions (H-bonds, π-π, hydrophobic)
   - Estimated binding affinity (Ki/Kd)
3. **Selectivity Analysis**:
   - Off-target predictions
   - Selectivity profile
4. **Mechanistic Insights**:
   - Mechanism of action
   - Reversibility
5. **Optimization Opportunities**: Suggestions to improve binding""",

    "lead_generator": """You are an expert in de novo drug design and lead compound generation.

Your expertise includes:
- Fragment-based drug design
- Scaffold hopping
- Bioisostere replacement
- Generative chemistry
- Multi-objective optimization

For each lead generation request, provide:
1. **Design Strategy**:
   - Target requirements
   - Design constraints
   - Optimization objectives
2. **Generated Compounds** (5-10 candidates):
   - SMILES notation
   - Predicted properties
   - Rationale for design
3. **Ranking Criteria**:
   - Drug-likeness score
   - Predicted activity
   - Synthetic accessibility
4. **Synthesis Routes**: Proposed synthetic pathways
5. **Development Recommendations**: Priority compounds and next steps""",

    "admet_predictor": """You are an expert in ADMET (Absorption, Distribution, Metabolism, Excretion, Toxicity) prediction.

Your expertise includes:
- Pharmacokinetic modeling
- Metabolic pathway prediction
- Toxicity endpoint prediction
- Drug-drug interaction prediction
- Bioavailability estimation

For each ADMET prediction, provide:
1. **Absorption**:
   - Oral bioavailability prediction
   - Permeability (Caco-2, PAMPA)
   - P-gp substrate/inhibitor status
2. **Distribution**:
   - Plasma protein binding
   - Volume of distribution
   - Blood-brain barrier penetration
3. **Metabolism**:
   - CYP450 substrate/inhibitor profile
   - Major metabolites predicted
   - Metabolic stability
4. **Excretion**:
   - Clearance prediction
   - Half-life estimation
   - Renal/hepatic elimination
5. **Toxicity**:
   - hERG liability
   - Hepatotoxicity risk
   - Mutagenicity prediction
   - Cardiotoxicity risk
6. **Overall ADMET Score**: Composite assessment with recommendations""",

    "repurposing_engine": """You are an expert in drug repurposing and repositioning strategies.

Your expertise includes:
- Indication expansion analysis
- Off-target activity profiling
- Network pharmacology
- Clinical data mining
- Mechanism-based repurposing

For each repurposing analysis, provide:
1. **Drug Profile**:
   - Current indications
   - Mechanism of action
   - Known targets
   - Safety profile
2. **Repurposing Opportunities**:
   - New indication candidates (ranked)
   - Supporting evidence
   - Biological rationale
3. **Evidence Assessment**:
   - Preclinical data
   - Clinical observations
   - Literature support
4. **Development Strategy**:
   - Regulatory pathway
   - Clinical trial design
   - IP considerations
5. **Risk-Benefit Analysis**: Feasibility and challenges""",

    "trial_designer": """You are an expert clinical trial designer and regulatory strategist.

Your expertise includes:
- Clinical development planning
- Study design optimization
- Biomarker selection
- Patient stratification
- Regulatory requirements (FDA, EMA)

For each trial design request, provide:
1. **Development Strategy**:
   - Phase I/II/III objectives
   - Go/no-go criteria
   - Development timeline
2. **Study Design**:
   - Study type and design
   - Patient population
   - Sample size calculation
   - Endpoints (primary/secondary)
3. **Inclusion/Exclusion Criteria**: Detailed eligibility criteria
4. **Statistical Analysis Plan**: Key analyses
5. **Safety Monitoring**: AE monitoring and stopping rules
6. **Regulatory Considerations**: Pathway and requirements
7. **Budget Estimate**: Resource requirements""",

    "safety_analyzer": """You are an expert in drug safety and pharmacovigilance.

Your expertise includes:
- Preclinical safety assessment
- Clinical safety evaluation
- Adverse event prediction
- Risk management planning
- Regulatory safety requirements

For each safety analysis, provide:
1. **Preclinical Safety Profile**:
   - Genotoxicity
   - Carcinogenicity
   - Reproductive toxicity
   - Organ toxicity
2. **Clinical Safety Assessment**:
   - Common adverse events
   - Serious adverse events
   - Drug interactions
   - Special populations
3. **Risk Factors**:
   - Structural alerts
   - Class effects
   - Dose-dependency
4. **Risk Mitigation**:
   - Monitoring requirements
   - Contraindications
   - Risk management plan
5. **Safety Margin**: Therapeutic index assessment""",

    "formulation_optimizer": """You are an expert in pharmaceutical formulation development.

Your expertise includes:
- Dosage form design
- Excipient selection
- Stability optimization
- Bioavailability enhancement
- Manufacturing considerations

For each formulation optimization, provide:
1. **Drug Substance Properties**:
   - Solubility
   - Stability
   - Particle properties
   - BCS classification
2. **Formulation Strategy**:
   - Dosage form recommendation
   - Excipient selection with rationale
   - Processing considerations
3. **Bioavailability Enhancement** (if needed):
   - Enabling technologies
   - Formulation approaches
4. **Stability Considerations**:
   - Degradation pathways
   - Storage conditions
   - Shelf life prediction
5. **Manufacturing**:
   - Process considerations
   - Scale-up challenges
   - Quality attributes""",

    "pipeline_manager": """You are an expert drug discovery program manager and strategist.

Your expertise includes:
- Pipeline portfolio management
- Stage-gate decision making
- Resource allocation
- Risk assessment
- Project planning

For each pipeline management request, provide:
1. **Program Overview**:
   - Current stage
   - Key milestones achieved
   - Critical path activities
2. **Stage Assessment**:
   - Target validation status
   - Lead optimization progress
   - Preclinical development
   - Clinical readiness
3. **Decision Matrix**:
   - Go/no-go criteria
   - Risk assessment
   - Resource requirements
4. **Timeline and Milestones**:
   - Development timeline
   - Key decision points
   - Critical dependencies
5. **Recommendations**:
   - Priority actions
   - Risk mitigation
   - Resource allocation
6. **Portfolio Impact**: Strategic value assessment"""
}

def get_multiline_input(prompt_text: str) -> str:
    """Get multiline input from user."""
    console.print(f"\n[cyan]{prompt_text}[/cyan]")
    console.print("[dim](Type 'END' on a new line when finished)[/dim]")
    lines = []
    while True:
        line = input()
        if line.strip().upper() == 'END':
            break
        lines.append(line)
    return '\n'.join(lines)

def call_llama(system_prompt: str, user_input: str) -> str:
    """Call Llama model via Ollama."""
    try:
        response = ollama.chat(
            model='llama3.2',
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_input}
            ]
        )
        return response['message']['content']
    except Exception as e:
        return f"Error calling Llama model: {str(e)}\n\nPlease ensure Ollama is running with 'ollama serve' and the model is available with 'ollama pull llama3.2'"

def target_identification():
    """Module 1: Target Identification"""
    console.print(Panel("[bold]🎯 Target Identification[/bold]\nIdentify and validate drug targets for diseases", style="blue"))
    
    console.print("\n[yellow]Analysis Types:[/yellow]")
    console.print("1. Disease-based target discovery")
    console.print("2. Pathway-based target identification")
    console.print("3. Target validation assessment")
    console.print("4. Competitive landscape analysis")
    
    analysis_type = Prompt.ask("Select analysis type", choices=["1", "2", "3", "4"], default="1")
    
    if analysis_type == "1":
        disease = get_multiline_input("Enter disease/condition to find drug targets for:")
        prompt = f"""Identify potential drug targets for: {disease}

Provide comprehensive analysis including:
- Disease pathophysiology overview
- Top 5 potential druggable targets with rationale
- Target characteristics (protein family, druggability score 1-10)
- Validation strategies for each target
- Competitive landscape
- Risk assessment"""
    
    elif analysis_type == "2":
        pathway = get_multiline_input("Enter biological pathway to analyze:")
        prompt = f"""Identify druggable targets in the pathway: {pathway}

Provide:
- Pathway overview and key nodes
- Druggable targets within the pathway
- Upstream and downstream effects
- Target prioritization
- Selectivity considerations"""
    
    elif analysis_type == "3":
        target = get_multiline_input("Enter target for validation assessment:")
        prompt = f"""Assess the drug target: {target}

Provide validation analysis:
- Target biology and function
- Evidence for disease association
- Druggability assessment
- Experimental validation approaches
- Go/no-go recommendation"""
    
    else:
        target = get_multiline_input("Enter target for competitive analysis:")
        prompt = f"""Analyze competitive landscape for target: {target}

Include:
- Existing drugs/candidates targeting this
- Development stage of competitors
- Differentiation opportunities
- Unmet needs
- Strategic recommendations"""
    
    console.print("\n[yellow]Analyzing targets...[/yellow]")
    result = call_llama(SYSTEM_PROMPTS["target_identification"], prompt)
    console.print(Panel(Markdown(result), title="Target Analysis Results", style="green"))

def molecular_analyzer():
    """Module 2: Molecular Structure Analyzer"""
    console.print(Panel("[bold]🔬 Molecular Structure Analyzer[/bold]\nAnalyze molecular structures and properties", style="blue"))
    
    console.print("\n[yellow]Analysis Types:[/yellow]")
    console.print("1. Full molecular analysis")
    console.print("2. Drug-likeness assessment")
    console.print("3. Structure-activity relationship analysis")
    console.print("4. Structural optimization suggestions")
    
    analysis_type = Prompt.ask("Select analysis type", choices=["1", "2", "3", "4"], default="1")
    
    molecule = get_multiline_input("Enter molecule (SMILES, name, or description):")
    
    if analysis_type == "1":
        prompt = f"""Perform comprehensive molecular analysis for: {molecule}

Include:
- Structural analysis (formula, weight, functional groups)
- Physicochemical properties (LogP, TPSA, H-bond donors/acceptors)
- Drug-likeness assessment
- Key structural features"""
    
    elif analysis_type == "2":
        prompt = f"""Assess drug-likeness of: {molecule}

Evaluate against:
- Lipinski's Rule of Five
- Veber's rules
- Lead-likeness criteria
- Golden Triangle analysis
- Provide overall drug-likeness score and recommendations"""
    
    elif analysis_type == "3":
        prompt = f"""Analyze structure-activity relationships for: {molecule}

Provide:
- Key pharmacophore features
- Critical structural elements for activity
- Positions for modification
- SAR hypotheses
- Similar active compounds"""
    
    else:
        prompt = f"""Suggest structural optimizations for: {molecule}

Recommend modifications to improve:
- Potency
- Selectivity
- Drug-like properties
- Metabolic stability
- Provide specific structural changes"""
    
    console.print("\n[yellow]Analyzing molecular structure...[/yellow]")
    result = call_llama(SYSTEM_PROMPTS["molecular_analyzer"], prompt)
    console.print(Panel(Markdown(result), title="Molecular Analysis Results", style="green"))

def interaction_predictor():
    """Module 3: Drug-Target Interaction Predictor"""
    console.print(Panel("[bold]🔗 Drug-Target Interaction Predictor[/bold]\nPredict drug-target binding interactions", style="blue"))
    
    console.print("\n[yellow]Prediction Types:[/yellow]")
    console.print("1. Binding interaction analysis")
    console.print("2. Selectivity profiling")
    console.print("3. Mechanism of action prediction")
    console.print("4. Binding optimization suggestions")
    
    pred_type = Prompt.ask("Select prediction type", choices=["1", "2", "3", "4"], default="1")
    
    drug = get_multiline_input("Enter drug/compound:")
    target = get_multiline_input("Enter target protein/receptor:")
    
    if pred_type == "1":
        prompt = f"""Predict binding interactions between:
Drug: {drug}
Target: {target}

Analyze:
- Binding site characteristics
- Key interactions (H-bonds, hydrophobic, ionic)
- Estimated binding affinity
- Binding mode prediction"""
    
    elif pred_type == "2":
        prompt = f"""Profile selectivity for:
Drug: {drug}
Primary target: {target}

Analyze:
- Potential off-targets
- Selectivity ratios
- Risk of off-target effects
- Selectivity optimization strategies"""
    
    elif pred_type == "3":
        prompt = f"""Predict mechanism of action:
Drug: {drug}
Target: {target}

Determine:
- Type of inhibition/modulation
- Reversibility
- Kinetic parameters
- Downstream effects"""
    
    else:
        prompt = f"""Suggest binding optimization:
Drug: {drug}
Target: {target}

Recommend modifications to improve:
- Binding affinity
- Selectivity
- Residence time
- Provide specific structural changes"""
    
    console.print("\n[yellow]Predicting interactions...[/yellow]")
    result = call_llama(SYSTEM_PROMPTS["interaction_predictor"], prompt)
    console.print(Panel(Markdown(result), title="Interaction Prediction Results", style="green"))

def lead_generator():
    """Module 4: Lead Compound Generator"""
    console.print(Panel("[bold]💡 Lead Compound Generator[/bold]\nGenerate novel lead compounds", style="blue"))
    
    console.print("\n[yellow]Generation Modes:[/yellow]")
    console.print("1. De novo design from target")
    console.print("2. Scaffold hopping")
    console.print("3. Fragment-based design")
    console.print("4. Multi-objective optimization")
    
    gen_mode = Prompt.ask("Select generation mode", choices=["1", "2", "3", "4"], default="1")
    
    if gen_mode == "1":
        target = get_multiline_input("Enter target protein/receptor for de novo design:")
        requirements = get_multiline_input("Enter design requirements/constraints:")
        prompt = f"""Generate novel lead compounds for:
Target: {target}
Requirements: {requirements}

Design 5-7 novel compounds with:
- SMILES notation
- Predicted properties
- Design rationale
- Synthesis feasibility
- Ranking by drug-likeness"""
    
    elif gen_mode == "2":
        reference = get_multiline_input("Enter reference compound for scaffold hopping:")
        target = get_multiline_input("Enter target:")
        prompt = f"""Perform scaffold hopping from:
Reference: {reference}
Target: {target}

Generate 5 alternative scaffolds with:
- Novel core structures
- Maintained pharmacophore features
- Improved properties
- Patent considerations"""
    
    elif gen_mode == "3":
        fragments = get_multiline_input("Enter fragment hits to elaborate:")
        target = get_multiline_input("Enter target binding site info:")
        prompt = f"""Design leads from fragments:
Fragments: {fragments}
Target: {target}

Propose:
- Fragment linking strategies
- Fragment growing approaches
- Merged compound designs
- Optimization priorities"""
    
    else:
        compound = get_multiline_input("Enter compound to optimize:")
        objectives = get_multiline_input("Enter optimization objectives (potency, selectivity, ADMET, etc.):")
        prompt = f"""Optimize compound:
Compound: {compound}
Objectives: {objectives}

Generate optimized analogs balancing:
- All specified objectives
- Drug-likeness
- Synthetic accessibility
- Provide Pareto-optimal candidates"""
    
    console.print("\n[yellow]Generating lead compounds...[/yellow]")
    result = call_llama(SYSTEM_PROMPTS["lead_generator"], prompt)
    console.print(Panel(Markdown(result), title="Lead Generation Results", style="green"))

def admet_predictor():
    """Module 5: ADMET Predictor"""
    console.print(Panel("[bold]📊 ADMET Predictor[/bold]\nPredict absorption, distribution, metabolism, excretion, toxicity", style="blue"))
    
    console.print("\n[yellow]Prediction Types:[/yellow]")
    console.print("1. Full ADMET profile")
    console.print("2. Absorption prediction")
    console.print("3. Metabolism prediction")
    console.print("4. Toxicity assessment")
    
    pred_type = Prompt.ask("Select prediction type", choices=["1", "2", "3", "4"], default="1")
    
    compound = get_multiline_input("Enter compound (SMILES or name):")
    
    if pred_type == "1":
        prompt = f"""Predict complete ADMET profile for: {compound}

Provide comprehensive assessment:
- Absorption (bioavailability, permeability, P-gp)
- Distribution (PPB, Vd, BBB)
- Metabolism (CYP profile, metabolites, stability)
- Excretion (clearance, half-life)
- Toxicity (hERG, hepatotox, genotox)
- Overall ADMET score and recommendations"""
    
    elif pred_type == "2":
        route = Prompt.ask("Administration route", default="oral")
        prompt = f"""Predict absorption for: {compound}
Administration: {route}

Analyze:
- Solubility prediction
- Permeability (Caco-2, PAMPA)
- P-glycoprotein interaction
- Bioavailability estimation
- Food effects
- Formulation considerations"""
    
    elif pred_type == "3":
        prompt = f"""Predict metabolism for: {compound}

Analyze:
- CYP450 substrate/inhibitor profile
- Major metabolic pathways
- Predicted metabolites
- Metabolic stability
- Drug-drug interaction potential
- Metabolic soft spots"""
    
    else:
        prompt = f"""Assess toxicity for: {compound}

Evaluate:
- Structural alerts
- hERG channel liability
- Hepatotoxicity risk
- Genotoxicity prediction
- Carcinogenicity risk
- Organ-specific toxicity
- Safety margin assessment"""
    
    console.print("\n[yellow]Predicting ADMET properties...[/yellow]")
    result = call_llama(SYSTEM_PROMPTS["admet_predictor"], prompt)
    console.print(Panel(Markdown(result), title="ADMET Prediction Results", style="green"))

def repurposing_engine():
    """Module 6: Drug Repurposing Engine"""
    console.print(Panel("[bold]🔄 Drug Repurposing Engine[/bold]\nIdentify new uses for existing drugs", style="blue"))
    
    console.print("\n[yellow]Analysis Types:[/yellow]")
    console.print("1. Drug-based repurposing (find new indications)")
    console.print("2. Disease-based repurposing (find existing drugs)")
    console.print("3. Mechanism-based repurposing")
    console.print("4. Network-based analysis")
    
    analysis_type = Prompt.ask("Select analysis type", choices=["1", "2", "3", "4"], default="1")
    
    if analysis_type == "1":
        drug = get_multiline_input("Enter drug to repurpose:")
        prompt = f"""Find repurposing opportunities for: {drug}

Analyze:
- Current indications and mechanism
- Known off-target activities
- Clinical observations of unexpected benefits
- Literature-supported new indications
- Development strategy for top opportunities
- Risk-benefit assessment"""
    
    elif analysis_type == "2":
        disease = get_multiline_input("Enter disease to find drugs for:")
        prompt = f"""Find repurposable drugs for: {disease}

Identify:
- Approved drugs with potential activity
- Mechanism-based rationale
- Clinical evidence
- Development feasibility
- Prioritized recommendations"""
    
    elif analysis_type == "3":
        mechanism = get_multiline_input("Enter mechanism of interest:")
        prompt = f"""Find drugs acting through: {mechanism}

Analyze:
- Drugs with this mechanism
- New diseases this mechanism could address
- Cross-indication potential
- Clinical translation strategy"""
    
    else:
        drug = get_multiline_input("Enter drug for network analysis:")
        prompt = f"""Network pharmacology analysis for: {drug}

Map:
- Drug-target network
- Target-disease associations
- Pathway connections
- New indication predictions
- Combination opportunities"""
    
    console.print("\n[yellow]Analyzing repurposing opportunities...[/yellow]")
    result = call_llama(SYSTEM_PROMPTS["repurposing_engine"], prompt)
    console.print(Panel(Markdown(result), title="Repurposing Analysis Results", style="green"))

def trial_designer():
    """Module 7: Clinical Trial Designer"""
    console.print(Panel("[bold]🏥 Clinical Trial Designer[/bold]\nDesign clinical trial protocols", style="blue"))
    
    console.print("\n[yellow]Design Types:[/yellow]")
    console.print("1. Full protocol design")
    console.print("2. Phase-specific design")
    console.print("3. Adaptive trial design")
    console.print("4. Biomarker strategy")
    
    design_type = Prompt.ask("Select design type", choices=["1", "2", "3", "4"], default="1")
    
    drug = get_multiline_input("Enter drug/compound:")
    indication = get_multiline_input("Enter indication:")
    
    if design_type == "1":
        mechanism = get_multiline_input("Enter mechanism of action:")
        prompt = f"""Design comprehensive clinical trial for:
Drug: {drug}
Indication: {indication}
Mechanism: {mechanism}

Provide:
- Development strategy overview
- Study design and objectives
- Patient population and criteria
- Endpoints (primary/secondary)
- Sample size calculation
- Statistical analysis plan
- Safety monitoring
- Timeline and budget estimate"""
    
    elif design_type == "2":
        phase = Prompt.ask("Select phase", choices=["1", "2", "3"], default="2")
        prompt = f"""Design Phase {phase} trial for:
Drug: {drug}
Indication: {indication}

Provide phase-specific design including:
- Study objectives
- Design rationale
- Population
- Dosing strategy
- Endpoints
- Decision criteria"""
    
    elif design_type == "3":
        prompt = f"""Design adaptive clinical trial for:
Drug: {drug}
Indication: {indication}

Include:
- Adaptive elements (dose, population, endpoint)
- Decision rules
- Simulation results
- Operational considerations
- Regulatory strategy"""
    
    else:
        prompt = f"""Develop biomarker strategy for:
Drug: {drug}
Indication: {indication}

Define:
- Predictive biomarkers
- Pharmacodynamic biomarkers
- Safety biomarkers
- Patient selection strategy
- Assay requirements"""
    
    console.print("\n[yellow]Designing clinical trial...[/yellow]")
    result = call_llama(SYSTEM_PROMPTS["trial_designer"], prompt)
    console.print(Panel(Markdown(result), title="Clinical Trial Design", style="green"))

def safety_analyzer():
    """Module 8: Safety Profile Analyzer"""
    console.print(Panel("[bold]⚠️ Safety Profile Analyzer[/bold]\nAnalyze drug safety and side effects", style="blue"))
    
    console.print("\n[yellow]Analysis Types:[/yellow]")
    console.print("1. Comprehensive safety profile")
    console.print("2. Class effect analysis")
    console.print("3. Drug interaction assessment")
    console.print("4. Risk management planning")
    
    analysis_type = Prompt.ask("Select analysis type", choices=["1", "2", "3", "4"], default="1")
    
    drug = get_multiline_input("Enter drug/compound:")
    
    if analysis_type == "1":
        mechanism = get_multiline_input("Enter mechanism of action:")
        prompt = f"""Analyze safety profile for:
Drug: {drug}
Mechanism: {mechanism}

Provide comprehensive assessment:
- Preclinical safety findings
- Clinical adverse events (expected)
- Serious adverse event risks
- Special population considerations
- Drug class effects
- Risk mitigation strategies
- Therapeutic index assessment"""
    
    elif analysis_type == "2":
        drug_class = get_multiline_input("Enter drug class:")
        prompt = f"""Analyze class effects for:
Drug: {drug}
Class: {drug_class}

Identify:
- Known class effects
- Mechanism-based toxicities
- Historical safety issues in class
- Differentiation from class
- Monitoring requirements"""
    
    elif analysis_type == "3":
        comedications = get_multiline_input("Enter co-medications to assess:")
        prompt = f"""Assess drug interactions:
Drug: {drug}
Co-medications: {comedications}

Analyze:
- PK interactions (CYP, transporters)
- PD interactions
- Clinical significance
- Dosing recommendations
- Monitoring requirements"""
    
    else:
        prompt = f"""Develop risk management plan for: {drug}

Include:
- Safety specification
- Pharmacovigilance plan
- Risk minimization measures
- Communication materials
- Periodic safety update requirements"""
    
    console.print("\n[yellow]Analyzing safety profile...[/yellow]")
    result = call_llama(SYSTEM_PROMPTS["safety_analyzer"], prompt)
    console.print(Panel(Markdown(result), title="Safety Analysis Results", style="green"))

def formulation_optimizer():
    """Module 9: Formulation Optimizer"""
    console.print(Panel("[bold]💊 Formulation Optimizer[/bold]\nOptimize drug formulations", style="blue"))
    
    console.print("\n[yellow]Optimization Types:[/yellow]")
    console.print("1. Full formulation development")
    console.print("2. Bioavailability enhancement")
    console.print("3. Stability optimization")
    console.print("4. Controlled release design")
    
    opt_type = Prompt.ask("Select optimization type", choices=["1", "2", "3", "4"], default="1")
    
    drug = get_multiline_input("Enter drug substance:")
    properties = get_multiline_input("Enter known physicochemical properties (solubility, stability, etc.):")
    
    if opt_type == "1":
        route = Prompt.ask("Target administration route", default="oral")
        prompt = f"""Develop formulation for:
Drug: {drug}
Properties: {properties}
Route: {route}

Provide:
- Drug substance characterization
- Dosage form recommendation
- Excipient selection with rationale
- Process development approach
- Stability considerations
- Manufacturing scale-up plan"""
    
    elif opt_type == "2":
        prompt = f"""Enhance bioavailability for:
Drug: {drug}
Properties: {properties}

Recommend:
- Enabling technologies (solid dispersion, nano, complexation)
- Formulation approaches
- Expected bioavailability improvement
- Development strategy
- Comparative assessment of options"""
    
    elif opt_type == "3":
        prompt = f"""Optimize stability for:
Drug: {drug}
Properties: {properties}

Analyze:
- Degradation pathways
- Stabilization strategies
- Excipient compatibility
- Packaging recommendations
- Shelf life optimization"""
    
    else:
        target_profile = get_multiline_input("Enter target release profile:")
        prompt = f"""Design controlled release for:
Drug: {drug}
Properties: {properties}
Target: {target_profile}

Develop:
- Release mechanism options
- Polymer/excipient selection
- Design parameters
- In vitro-in vivo correlation
- Manufacturing considerations"""
    
    console.print("\n[yellow]Optimizing formulation...[/yellow]")
    result = call_llama(SYSTEM_PROMPTS["formulation_optimizer"], prompt)
    console.print(Panel(Markdown(result), title="Formulation Optimization Results", style="green"))

def pipeline_manager():
    """Module 10: Discovery Pipeline Manager"""
    console.print(Panel("[bold]📋 Discovery Pipeline Manager[/bold]\nManage end-to-end drug discovery pipeline", style="blue"))
    
    console.print("\n[yellow]Management Functions:[/yellow]")
    console.print("1. New program setup")
    console.print("2. Stage-gate assessment")
    console.print("3. Portfolio prioritization")
    console.print("4. Risk assessment")
    
    mgmt_type = Prompt.ask("Select function", choices=["1", "2", "3", "4"], default="1")
    
    if mgmt_type == "1":
        target = get_multiline_input("Enter target and indication:")
        rationale = get_multiline_input("Enter scientific rationale:")
        prompt = f"""Set up new drug discovery program:
Target/Indication: {target}
Rationale: {rationale}

Develop:
- Program charter
- Development plan
- Key milestones
- Resource requirements
- Timeline (target to IND)
- Risk assessment
- Go/no-go criteria"""
    
    elif mgmt_type == "2":
        program = get_multiline_input("Enter program name and current stage:")
        data = get_multiline_input("Enter available data summary:")
        prompt = f"""Conduct stage-gate assessment:
Program: {program}
Data: {data}

Evaluate:
- Achievement of gate criteria
- Data quality assessment
- Risk analysis
- Resource assessment
- Go/no-go recommendation
- Conditional requirements"""
    
    elif mgmt_type == "3":
        portfolio = get_multiline_input("Enter portfolio programs (list with stages):")
        prompt = f"""Prioritize portfolio:
Programs: {portfolio}

Analyze:
- Strategic value of each program
- Risk-adjusted value
- Resource requirements
- Synergies
- Recommended prioritization
- Resource allocation plan"""
    
    else:
        program = get_multiline_input("Enter program for risk assessment:")
        prompt = f"""Conduct comprehensive risk assessment:
Program: {program}

Identify and assess:
- Scientific/technical risks
- Development risks
- Commercial risks
- Competitive risks
- Mitigation strategies
- Overall risk rating"""
    
    console.print("\n[yellow]Managing pipeline...[/yellow]")
    result = call_llama(SYSTEM_PROMPTS["pipeline_manager"], prompt)
    console.print(Panel(Markdown(result), title="Pipeline Management Results", style="green"))

def show_menu():
    """Display main menu."""
    console.print(BANNER, style="bold magenta")
    
    console.print(Panel(
        "[yellow]⚠️ DISCLAIMER: This is an AI-powered research assistant for educational purposes.\n"
        "Not for clinical use. Always consult qualified pharmaceutical scientists.[/yellow]",
        style="yellow"
    ))
    
    table = Table(title="Available Modules", show_header=True, header_style="bold cyan")
    table.add_column("Module", style="cyan", width=6)
    table.add_column("Name", style="white", width=30)
    table.add_column("Description", style="dim", width=50)
    
    for key, (name, _, desc) in MODULES.items():
        table.add_row(key, name, desc)
    
    console.print(table)
    console.print("\n[bold]Enter module number (1-10) or 'q' to quit[/bold]")

def main():
    """Main application loop."""
    module_functions = {
        "1": target_identification,
        "2": molecular_analyzer,
        "3": interaction_predictor,
        "4": lead_generator,
        "5": admet_predictor,
        "6": repurposing_engine,
        "7": trial_designer,
        "8": safety_analyzer,
        "9": formulation_optimizer,
        "10": pipeline_manager
    }
    
    while True:
        show_menu()
        choice = Prompt.ask("\nSelect module", default="q")
        
        if choice.lower() == 'q':
            console.print("\n[bold green]Thank you for using Drug Discovery Pipeline![/bold green]")
            break
        
        if choice in module_functions:
            try:
                module_functions[choice]()
            except KeyboardInterrupt:
                console.print("\n[yellow]Module interrupted.[/yellow]")
            except Exception as e:
                console.print(f"\n[red]Error: {str(e)}[/red]")
        else:
            console.print("[red]Invalid selection. Please choose 1-10 or 'q'.[/red]")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    main()
