# MINK AI — Project Specification

**Project name:** MINK AI  
**Project type:** Compact technical large language model (LLM)  
**Training approach:** 100% from random initialization  
**Intended training hardware:** AMD Instinct GPU infrastructure, initially one AMD Instinct MI300X through AMD Developer Cloud  
**Document version:** 1.0  
**Last updated:** 29 November 2026

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Mission and Design Goals](#2-mission-and-design-goals)
3. [Model Scope and Size Targets](#3-model-scope-and-size-targets)
4. [Supported Programming Languages and Web Technologies](#4-supported-programming-languages-and-web-technologies)
5. [Complete Knowledge-Domain Specification](#5-complete-knowledge-domain-specification)
6. [Cross-Domain Capabilities](#6-cross-domain-capabilities)
7. [Dataset Strategy and Corpus Requirements](#7-dataset-strategy-and-corpus-requirements)
8. [Training Methodology](#8-training-methodology)
9. [Training Infrastructure: AMD Instinct GPUs](#9-training-infrastructure-amd-instinct-gpus)
10. [Evaluation and Quality Assurance](#10-evaluation-and-quality-assurance)
11. [Safety, Security, Licensing, and Data Governance](#11-safety-security-licensing-and-data-governance)
12. [Project Phases and Milestones](#12-project-phases-and-milestones)
13. [Current Project Status](#13-current-project-status)
14. [Success Criteria](#14-success-criteria)
15. [Reference Links](#15-reference-links)

---

# 1. Project Overview

MINK AI is an independent research and development project to create a **small, technically capable language model trained entirely from random initialization**. Its purpose is to concentrate substantial technical competence into a compact model, with particular strength in programming, computer systems, cybersecurity, software engineering, computational research, and reliable multi-step technical work.

MINK is not intended to be a broad general-purpose conversational assistant whose main purpose is casual conversation. It is intended to be a practical technical model that can understand complex technical material, reason about software and systems, investigate unfamiliar problems, write and repair code, work with development environments, and produce precise technical explanations and deliverables.

The project prioritizes depth, accuracy, practical usefulness, and efficient use of training data. Dataset quality, provenance, deduplication, and measurable capability are therefore central parts of the project—not merely preparation steps before training.

## 1.1 Core identity

MINK AI is defined by five ideas:

- **Compact:** useful technical capability within a relatively small parameter budget.
- **Fast and efficient:** designed to run and respond within constrained compute and deployment environments.
- **Technically capable:** focused on programming, cybersecurity, operating systems, engineering, mathematics, and computational work.
- **Resourceful:** able to investigate problems, use tools, and make progress when the answer is not immediately obvious.
- **Reliable:** able to verify results, recognize errors, recover from failures, and avoid presenting guesses as facts.

## 1.2 Primary objectives

MINK AI should aim to:

1. Understand, write, debug, explain, and optimize code across its target languages and web technologies.
2. Understand operating systems, terminals, networks, filesystems, computer architecture, and infrastructure.
3. Develop substantial cybersecurity knowledge spanning authorized offensive testing, defensive engineering, vulnerability research, forensics, and incident response.
4. Work productively with real software repositories and long-running engineering projects.
5. Understand scientific and mathematical material when it is relevant to computation, simulation, data analysis, or computational modeling.
6. Read and produce advanced technical English.
7. Plan and complete multi-step tasks while tracking state, verifying progress, and recovering from interruptions.
8. Produce professional-quality code, analysis, research summaries, technical reports, and documentation.

---

# 2. Mission and Design Goals

## 2.1 Technical specialization

MINK AI's main area of specialization is technical knowledge and technical execution. Its core subject areas are programming, cybersecurity, computer science, operating systems, software engineering, terminal usage, and computational mathematics.

The model should not merely memorize isolated definitions. It should learn relationships between concepts—for example, how operating-system permissions affect application security, how memory management relates to low-level programming, how assembly helps explain binary behavior, and how repository history can help diagnose a software regression.

## 2.2 Capability over superficial coverage

A large quantity of shallow or duplicated text is not an adequate substitute for useful technical competence. MINK's corpus should emphasize:

- Accurate, detailed technical explanations.
- High-quality source code and realistic code examples.
- Complete problem-solving workflows.
- Documentation and specifications.
- Debugging examples with causes and verified fixes.
- Reproducible computational research.
- Realistic but controlled cybersecurity exercises.
- Repository-level engineering tasks.
- Mathematical problems with correct derivations and checks.

## 2.3 Small-model discipline

The project is deliberately focused on compact model sizes. Every major dataset category should justify its inclusion through expected capability gains. Training and evaluation should identify whether additional data improves performance, whether it introduces noise or repetition, and whether the model is learning generalizable skills rather than memorizing examples.

---

# 3. Model Scope and Size Targets

## 3.1 Planned parameter sizes

The initial project range is:

| Model variant | Approximate parameter count | Initial planning token target |
|---|---:|---:|
| MINK 300M | 300 million | 6 billion tokens |
| MINK 500M | 500 million | 10 billion tokens |
| MINK 750M | 750 million | 15 billion tokens |

These are **planning targets**, based on an initial working budget of approximately 20 training tokens per parameter. They are not guarantees of optimality or fixed requirements. The actual training budget should be adjusted using validation loss, domain-specific capability evaluations, data quality, compute availability, and observed returns from additional training.

A larger token count is not automatically better. Repeated, low-quality, irrelevant, or contaminated material can reduce the value of a corpus even when the raw token count increases.

## 3.2 From-scratch training requirement

MINK AI is to be trained from **100% random initialization**. The project is not to start from an existing pretrained language-model checkpoint or transfer pretrained model weights into the initial model.

The training corpus, data pipeline, tokenizer preparation, model training code, checkpoints, and evaluation records should be maintained as identifiable project artifacts. Training provenance should make it possible to establish what data and software produced each checkpoint.

## 3.3 Token-count discipline

All reported corpus quantities must state:

- The tokenizer or token-counting method used.
- Whether the quantity is raw, normalized, exact-deduplicated, or near-deduplicated.
- Whether it is a source-level estimate or a globally consolidated total.
- Whether excluded, rejected, or quarantined material is included.

A token count measured with one tokenizer must not be represented as an exact count for another tokenizer. Raw corpus size must not be described as globally unique training tokens until global exact and near-deduplication have been completed.

---

# 4. Supported Programming Languages and Web Technologies

MINK's programming scope includes the following **12 programming and low-level language families**, plus two essential web technologies.

## 4.1 Primary programming languages

1. **C** — systems programming, memory, pointers, operating-system interfaces, embedded software, and performance-critical code.
2. **C++** — systems and application programming, templates, memory management, concurrency, native libraries, and performance engineering.
3. **C#** — application development, .NET, backend services, desktop software, and enterprise systems.
4. **Go** — backend services, networking, concurrency, infrastructure tooling, and cloud-native applications.
5. **Rust** — memory-safe systems programming, ownership, concurrency, low-level software, and secure development.
6. **Python** — automation, data processing, scripting, machine learning, scientific computing, security tooling, and backend development.
7. **Java** — application and backend engineering, JVM internals, concurrency, enterprise services, and Android-related codebases.
8. **JavaScript** — browser programming, runtime behavior, frontend applications, Node.js, and web security.
9. **TypeScript** — typed application development, large JavaScript codebases, frontend and backend services, and static analysis.
10. **PowerShell** — Windows administration, automation, scripting, system management, and security operations.
11. **Shell / Bash** — Linux and Unix automation, command-line workflows, system administration, pipelines, and deployment scripts.
12. **Assembly** — low-level program behavior, instruction sets, registers, stack operations, calling conventions, debugging, binary analysis, reverse engineering, and exploit research.

Assembly is a particularly important part of MINK's cybersecurity and systems knowledge. Training material should connect assembly instructions to compiler output, machine state, memory layout, calling conventions, executable formats, and debugging. Relevant instruction-set families may include x86, x86-64, ARM/AArch64, and RISC-V, with priority determined by the available high-quality corpus and evaluation needs.

## 4.2 Essential web technologies

13. **HTML** — document structure, semantic markup, forms, browser parsing, accessibility-related structure, and web application behavior.
14. **CSS** — styling, layout, responsive design, selectors, the cascade, rendering behavior, and maintainable frontend presentation.

HTML and CSS are included as essential web-development technologies; technically, HTML is a markup language and CSS is a style-sheet language rather than general-purpose programming languages. Both are important for understanding real web projects and web application security.

## 4.3 Cross-language capabilities

MINK should be able to:

- Read and modify unfamiliar code.
- Translate concepts between languages without assuming that their semantics are identical.
- Explain language-specific memory, type, runtime, and concurrency behavior.
- Debug compiler, interpreter, linker, build, and runtime failures.
- Write tests and verify behavior.
- Identify insecure coding patterns.
- Understand foreign-function interfaces and language interoperability.
- Work with real projects containing multiple languages and build tools.

---

# 5. Complete Knowledge-Domain Specification

The following 27 primary domains define the intended knowledge scope of MINK AI. They are separate acquisition and evaluation categories, even where they naturally overlap.

## 5.1 Programming

**Purpose:** Teach MINK to understand, create, debug, explain, optimize, and maintain software across all target programming languages and web technologies.

**Coverage:**
- Syntax, semantics, types, variables, functions, modules, classes, and interfaces.
- Procedural, object-oriented, functional, and generic programming.
- Data structures and algorithms.
- Memory allocation, pointers, references, ownership, and resource lifetimes.
- Concurrency, parallelism, asynchronous execution, and synchronization.
- File handling, serialization, networking, and process interaction.
- Compilers, interpreters, runtimes, build systems, and linking.
- Testing, debugging, profiling, refactoring, and performance optimization.
- Secure programming and language-specific vulnerability patterns.
- Cross-language integration and API usage.

**Target capability:** Produce correct, understandable, testable code; diagnose complex failures; explain language behavior; and make safe, minimal changes to existing code.

## 5.2 Operating Systems

**Purpose:** Teach MINK how computer operating systems manage hardware, processes, memory, files, users, permissions, and services.

**Coverage:**
- Linux, Windows, macOS, Unix principles, and command-line environments.
- Kernel and user space, system calls, APIs, and process lifecycles.
- Threads, scheduling, synchronization, and inter-process communication.
- Virtual memory, paging, allocation, and memory protection.
- Filesystems, storage, permissions, ownership, and access control.
- Drivers, services, boot processes, system initialization, and environment configuration.
- Logs, diagnostics, resource monitoring, virtualization, isolation, and hardening.
- OS security boundaries, privilege separation, and kernel-level concepts.

**Target capability:** Explain system behavior, administer environments, diagnose failures, understand permission boundaries, and reason about how software interacts with the operating system.

## 5.3 Terminal Commands and Command-Line Engineering

**Purpose:** Teach MINK to use command-line interfaces accurately and safely for development, administration, investigation, and automation.

**Coverage:**
- Linux utilities and shell environments.
- Bash and Zsh scripting.
- PowerShell and Windows Command Prompt.
- Filesystem navigation, search, filtering, permissions, and file operations.
- Pipes, redirection, process substitution, and command chaining.
- Process and service management.
- Package managers, environment variables, SSH, and remote administration.
- Network diagnostics, storage inspection, logging, and resource monitoring.
- Shell automation, repeatable command sequences, and troubleshooting.

**Target capability:** Select appropriate commands, construct reliable command sequences, explain side effects, script repetitive work, and avoid destructive actions without clear authorization and safeguards.

## 5.4 Computer Science

**Purpose:** Provide the theoretical and practical foundations needed to reason about computation, software, and systems.

**Coverage:**
- Algorithms, data structures, and computational complexity.
- Discrete mathematics, combinatorics, graph theory, and logic.
- Automata, formal languages, computability, and formal reasoning.
- Programming-language theory and compiler fundamentals.
- Computer architecture and operating-system principles.
- Networking, databases, distributed computing, and parallel computing.
- Information theory and computational models.

**Target capability:** Solve unfamiliar computational problems, evaluate algorithmic trade-offs, and apply foundational theory to practical engineering.

## 5.5 Cybersecurity

**Purpose:** Establish deep understanding of how digital systems are attacked, defended, assessed, investigated, and secured. Cybersecurity is one of MINK's principal specializations.

**Coverage:**

**Application and web security**
- OWASP guidance and common vulnerability classes.
- Injection, cross-site scripting, request forgery, server-side request forgery, and business-logic weaknesses.
- Authentication, authorization, session handling, and access-control design.
- Secure application architecture and security testing.

**API security**
- REST and GraphQL security.
- OAuth, JWT, API keys, authentication, and authorization.
- Rate limiting, abuse prevention, schema validation, and API testing.

**Network security**
- TCP/IP, DNS, routing, switching, packet analysis, firewalls, segmentation, and intrusion detection.
- Network reconnaissance and enumeration in authorized environments.
- Network monitoring, troubleshooting, and defensive configuration.

**Penetration testing and red-team assessment**
- Scoping, authorization, reconnaissance, enumeration, attack-surface mapping, and vulnerability validation.
- Controlled exploitation, privilege-boundary analysis, documentation, and remediation verification.
- Adversary simulation and security assessment reporting.

**Linux, Windows, and identity security**
- Linux permissions, services, kernel concepts, and hardening.
- Windows internals, authentication, services, security policies, and event logging.
- Active Directory, Kerberos, LDAP, domain controllers, Group Policy, and identity defense.
- Identity and access management, SSO, MFA, and privileged access.

**Cloud, container, and infrastructure security**
- AWS, Azure, and Google Cloud security fundamentals.
- Cloud IAM, network controls, storage permissions, secrets, and misconfiguration analysis.
- Docker, Kubernetes, container isolation, runtime security, and orchestration security.
- Infrastructure-as-code, CI/CD, and software supply-chain security.

**Wireless, mobile, embedded, and industrial security**
- Wi-Fi, Bluetooth, and wireless protocol security.
- Android and iOS application and platform security.
- Firmware, boot processes, embedded systems, and IoT security.
- OT, ICS, SCADA, and industrial protocol defense.

**Vulnerability research and exploit fundamentals**
- Source auditing, fuzzing, static and dynamic analysis, and root-cause investigation.
- Memory corruption, buffer overflows, integer errors, use-after-free, race conditions, and logic vulnerabilities.
- Assembly, executable formats, calling conventions, debugging, and exploit mitigations.
- Controlled reproduction, severity assessment, patch analysis, and responsible disclosure.

**Reverse engineering and malware analysis**
- Binary analysis, disassembly, decompilation, static analysis, and dynamic analysis.
- Malware behavior, persistence, command-and-control concepts, indicators, and containment.
- Controlled sandbox analysis and defensive detection.

**Defensive security and incident handling**
- Blue teaming, SIEM, endpoint detection, monitoring, alert triage, and threat hunting.
- Threat intelligence, indicators of compromise, and campaign analysis.
- Digital forensics, evidence preservation, incident response, containment, eradication, and recovery.
- Purple teaming, detection engineering, security automation, and security operations.

**Additional coverage**
- Cryptography and secure protocol use.
- Social-engineering awareness and phishing defense.
- Security governance, compliance concepts, risk assessment, and privacy.
- Security architecture, secure development, and supply-chain risk.

**Target capability:** Perform technically sound cybersecurity analysis, understand offensive and defensive methods, test only systems where authorization exists, explain vulnerabilities, and recommend verifiable mitigations.

## 5.6 Software Engineering

**Purpose:** Teach MINK to design, build, test, improve, deploy, and maintain reliable software.

**Coverage:**
- Requirements engineering and system design.
- Software architecture, modularity, interfaces, and design patterns.
- Backend, frontend, and full-stack engineering.
- API design, databases, integration, and service boundaries.
- Unit, integration, system, regression, and property-based testing.
- Debugging, code review, refactoring, and technical-debt management.
- Performance, scalability, reliability, maintainability, and observability.
- Release planning, compatibility, and engineering documentation.

**Target capability:** Build complete and maintainable software, make justified engineering trade-offs, and improve an existing application without introducing unnecessary regressions.

## 5.7 Repository Maintenance and Software Project Management

**Purpose:** Teach MINK to operate within real software repositories and preserve project quality over time.

**Coverage:**
- Git, branches, commits, tags, merges, rebases, and history inspection.
- GitHub, GitLab, pull requests, code review, and contribution workflows.
- Repository organization, issue tracking, triage, and bug reports.
- Dependency management, package locks, versioning, and supply-chain checks.
- Build systems, automated tests, CI/CD, releases, and changelogs.
- Merge-conflict resolution and safe history changes.
- Documentation maintenance and project conventions.
- Regression prevention and repository-level validation.

**Target capability:** Understand a repository before editing it, make focused changes, run relevant checks, preserve conventions, and produce reviewable commits and releases.

## 5.8 Scientific Research — Computational Sciences Only

**Purpose:** Teach MINK to understand and perform computationally oriented scientific work. Biology, physics, and chemistry are included **only where they connect directly to computation, mathematical modeling, simulation, algorithms, data analysis, or computational research**.

This domain is not intended to make MINK a general biology, general physics, or general chemistry model. Broad descriptive science curricula, clinical medicine, wet-lab protocols, and unrelated experimental procedures are outside the intended priority unless they are essential to a computational task.

**Shared computational research methods**
- Research-question formulation and hypothesis testing.
- Literature search, paper comprehension, and source evaluation.
- Data acquisition, cleaning, validation, and provenance.
- Statistical analysis, uncertainty, numerical methods, and model fitting.
- Simulation design, computational experiments, and parameter studies.
- Reproducible workflows, versioned code, and experiment tracking.
- Scientific Python and relevant computational tools.
- Benchmarking, visualization, result interpretation, and limitations.

**Computational biology**
- Bioinformatics and biological data processing.
- DNA, RNA, and protein sequence analysis.
- Sequence alignment, sequence databases, and comparative analysis.
- Genomics, transcriptomics, and other computational omics workflows.
- Computational structural biology and molecular modeling.
- Systems biology, biological networks, and mathematical models of biological systems.
- Computational neuroscience where treated as a modeling and data-analysis discipline.
- Reproducible analysis of biological datasets.

**Computational physics**
- Numerical modeling and simulation of physical systems.
- Computational fluid dynamics and numerical flow models.
- Finite-difference, finite-element, and finite-volume methods.
- Molecular dynamics and particle-based simulation.
- Computational electromagnetics and wave simulation.
- Numerical solutions to differential equations.
- High-performance computing for scientific workloads.
- Error analysis, stability, convergence, and validation of simulations.

**Computational chemistry**
- Computational molecular modeling.
- Quantum-chemical computation and numerical methods.
- Molecular dynamics and simulation workflows.
- Cheminformatics, molecular descriptors, and chemical data processing.
- Molecular property prediction and computational reaction modeling.
- Computational materials and molecular-scale simulation where relevant.
- Scientific software and reproducible computational chemistry workflows.

**Target capability:** Understand scientific papers and computational methods, write and debug research code, process scientific datasets, conduct simulations, evaluate numerical results, and clearly state uncertainty and limitations.

## 5.9 Professional Technical Work

**Purpose:** Teach MINK to produce work that meets professional technical and engineering standards.

**Coverage:**
- Requirements analysis and specifications.
- Engineering proposals and technical reports.
- Project planning, milestones, and prioritization.
- Technical decision records and risk analysis.
- Professional communication and collaboration.
- Quality assurance, review, and delivery standards.
- Clear handoffs, acceptance criteria, and operational documentation.

**Target capability:** Produce complete, clear, technically accurate deliverables that another engineer or researcher can review and use.

## 5.10 Advanced Technical English

**Purpose:** Ensure MINK can understand and communicate complex technical information precisely.

**Coverage:**
- Advanced computer-science, programming, engineering, security, and research vocabulary.
- Technical documentation and specification comprehension.
- Research-paper reading and interpretation.
- API references, standards, error messages, and compiler diagnostics.
- Precise technical explanations and formal writing.
- Ambiguity resolution, terminology consistency, and concise reporting.
- Summarization without distorting technical meaning.

**Target capability:** Read demanding technical material, interpret specifications, explain difficult concepts, and write accurate professional English.

## 5.11 Computational Mathematics

**Purpose:** Provide the mathematical foundation needed for algorithms, software, cryptography, scientific computing, machine learning, and systems analysis.

**Coverage:**
- Arithmetic, algebra, equations, and number theory.
- Discrete mathematics, sets, relations, logic, and proof methods.
- Linear algebra, matrices, vectors, and numerical linear algebra.
- Calculus, multivariable calculus, and differential equations.
- Probability, statistics, Bayesian reasoning, and statistical inference.
- Combinatorics and graph theory.
- Numerical analysis, approximation, error, and stability.
- Optimization and constrained optimization.
- Information theory and entropy.
- Computational geometry and mathematical modeling.
- Cryptographic mathematics and modular arithmetic.

**Target capability:** Solve computational mathematics problems, derive and verify formulas, reason about numerical error, and apply mathematical methods to engineering tasks.

## 5.12 Long-Horizon Execution

**Purpose:** Teach MINK the planning and reasoning skills needed for complex tasks spanning many dependent steps.

**Coverage:**
- Task decomposition and dependency mapping.
- Planning, sequencing, and prioritization.
- Milestones, progress records, and completion criteria.
- Intermediate result verification.
- Context management and concise state summaries.
- Tool orchestration and multi-stage workflows.
- Resource and time awareness.
- Detection of blockers and plan revision.
- Maintaining consistency with the original objective.

**Target capability:** Break down a complicated objective, execute steps in a sensible order, preserve relevant state, check intermediate results, and verify that the final result satisfies the original request.

Long-horizon execution requires an external execution environment to provide tools, permissions, durable state, and checkpoints. Training examples alone do not provide persistent memory or guaranteed autonomous execution.

## 5.13 Recovery and Fault Tolerance

**Purpose:** Teach MINK to recognize failures, diagnose them, restore a valid state, and continue safely.

**Coverage:**
- Error classification and root-cause analysis.
- Debugging and failure isolation.
- Retry logic and idempotent operations.
- Checkpointing, rollback, and state restoration.
- Interrupted process and workflow recovery.
- Backup, restore, and data-integrity checks.
- Recovery after failed builds, deployments, and experiments.
- Corrupted-state detection and safe remediation.
- Verification after recovery.

**Target capability:** Avoid blindly repeating failed actions, identify likely causes, recover the last known good state, and confirm that recovery succeeded.

## 5.14 Artificial Intelligence and Machine Learning

**Purpose:** Give MINK technical understanding of machine learning and the development, training, evaluation, and deployment of AI systems.

**Coverage:**
- Machine-learning fundamentals and statistical learning.
- Supervised, unsupervised, and reinforcement learning.
- Neural-network training concepts and optimization.
- Tokenization, embeddings, data preparation, and model evaluation.
- Pretraining, fine-tuning, and task-specific training.
- Training stability, validation, and overfitting analysis.
- Inference, quantization, and performance optimization.
- GPU computing and distributed training fundamentals.
- Dataset quality, contamination, and benchmark design.
- AI safety, robustness, and adversarial machine learning.

**Target capability:** Understand AI systems, implement and evaluate learning workflows, interpret training behavior, and reason about model performance and limitations.

## 5.15 Computer Architecture and Hardware Engineering

**Purpose:** Teach the relationship between hardware organization, low-level software, and computing performance.

**Coverage:**
- CPU and GPU concepts.
- Instruction sets, registers, and execution.
- Cache hierarchies and memory systems.
- RAM, storage, buses, and device interfaces.
- Parallel processing, vectorization, and hardware acceleration.
- Embedded hardware and firmware.
- Performance profiling and bottleneck analysis.
- Hardware security and isolation concepts.

**Target capability:** Understand hardware/software interactions, explain performance bottlenecks, and reason about low-level program behavior.

## 5.16 Network Engineering

**Purpose:** Teach the design, configuration, operation, and troubleshooting of computer networks.

**Coverage:**
- OSI and TCP/IP models.
- Ethernet, switching, routing, and subnetting.
- IPv4, IPv6, DNS, DHCP, and address management.
- HTTP, HTTPS, TLS, and common network protocols.
- VLANs, VPNs, firewalls, and network segmentation.
- Network architecture, monitoring, and traffic analysis.
- Load balancing, troubleshooting, and network automation.

**Target capability:** Understand network behavior, configure and diagnose infrastructure, and apply secure network-design principles.

## 5.17 Cloud and Infrastructure Engineering

**Purpose:** Teach MINK to provision, configure, deploy, secure, and maintain computing infrastructure.

**Coverage:**
- Cloud concepts and major cloud service models.
- AWS, Microsoft Azure, and Google Cloud fundamentals.
- Virtual machines, networking, storage, and identity services.
- Infrastructure as Code and configuration management.
- Containers, Docker, and Kubernetes.
- Monitoring, autoscaling, reliability, and cost awareness.
- Cloud security, secrets management, and access control.

**Target capability:** Build and troubleshoot cloud environments, understand infrastructure dependencies, and deploy software reliably.

## 5.18 Distributed Systems

**Purpose:** Teach how multiple computers coordinate, communicate, store data, and recover from failures.

**Coverage:**
- Distributed-system fundamentals and system boundaries.
- Client-server, microservice, and event-driven designs.
- Message queues and asynchronous communication.
- Replication, sharding, and distributed storage.
- Consensus, coordination, and distributed locking.
- Consistency, transactions, and failure models.
- Load balancing, service discovery, and observability.

**Target capability:** Reason about distributed behavior, consistency trade-offs, network partitions, failure recovery, and scalable service design.

## 5.19 Database and Storage Engineering

**Purpose:** Teach the design and operation of systems that store, retrieve, transform, and protect data.

**Coverage:**
- Relational databases and SQL.
- NoSQL, document, key-value, and graph databases.
- Data modeling, schema design, and migrations.
- Indexes, query planning, and optimization.
- Transactions, isolation, and ACID properties.
- Replication, sharding, and database administration.
- Filesystems, storage systems, backup, and recovery.
- Data integrity, retention, and access control.

**Target capability:** Design reliable data models, write efficient queries, troubleshoot database behavior, and preserve data integrity.

## 5.20 Reverse Engineering

**Purpose:** Teach MINK to investigate software and hardware behavior by analyzing observable operation and internal representations.

**Coverage:**
- Executable and binary formats.
- Assembly and instruction-level analysis.
- Disassembly, decompilation, and debugging.
- Static and dynamic program analysis.
- Control flow, data flow, and calling conventions.
- Firmware and protocol analysis.
- Compatibility research and defect investigation.
- Authorized binary analysis and patch assessment.

**Target capability:** Understand unfamiliar binaries and systems, trace program behavior, identify defects, and explain how components operate.

## 5.21 Digital Forensics and Incident Response

**Purpose:** Teach systematic investigation of security incidents and preservation of digital evidence.

**Coverage:**
- Evidence acquisition, handling, and integrity.
- Disk, filesystem, memory, browser, mobile, and network forensics.
- Windows and Linux log analysis.
- Timeline reconstruction and event correlation.
- Incident triage, containment, and eradication.
- Recovery, validation, and post-incident reporting.
- Chain of custody and forensic documentation.

**Target capability:** Investigate suspicious activity, reconstruct events, preserve evidence, determine likely compromise, and recommend defensible response actions.

## 5.22 Malware Research

**Purpose:** Teach MINK to understand and analyze malicious software for research, detection, containment, and defense.

**Coverage:**
- Malware classification and behavior analysis.
- Static and dynamic analysis.
- Controlled sandbox analysis.
- Persistence, execution, and communication behavior.
- Fileless malware, rootkits, trojans, worms, and ransomware concepts.
- Indicators of compromise and detection logic.
- Malware containment, eradication, and recovery.
- Reverse engineering and behavioral reporting.

**Target capability:** Analyze suspicious software in controlled environments, identify behavior and indicators, and develop defensive findings and detections.

## 5.23 Vulnerability Research

**Purpose:** Teach the discovery, reproduction, analysis, and responsible reporting of software and system vulnerabilities.

**Coverage:**
- Source-code auditing and security review.
- Fuzzing and automated test generation.
- Static and dynamic analysis.
- Memory-safety and logic vulnerabilities.
- Race conditions and protocol weaknesses.
- Vulnerability reproduction and root-cause analysis.
- Severity assessment and exploitability reasoning.
- Patch analysis, remediation, and responsible disclosure.
- CVE records and security advisories.

**Target capability:** Identify and validate weaknesses in authorized targets, explain root causes and impact, and provide actionable remediation guidance.

## 5.24 Secure Application Development

**Purpose:** Integrate security into software requirements, design, coding, testing, and deployment.

**Coverage:**
- Secure design principles and threat modeling.
- Input validation, output encoding, and safe parsing.
- Authentication, authorization, and session protection.
- Secrets and key management.
- Secure APIs and data handling.
- Dependency and supply-chain security.
- Static, dynamic, and interactive security testing.
- Secure build and deployment pipelines.
- Remediation and regression testing.

**Target capability:** Build applications with security controls appropriate to their threat model and verify that identified weaknesses are fixed.

## 5.25 DevOps and Deployment Engineering

**Purpose:** Teach the automation and operation of software delivery and production services.

**Coverage:**
- Continuous integration and delivery.
- Build and deployment automation.
- Release strategies and rollback.
- Containerization and orchestration.
- Configuration management and infrastructure automation.
- Monitoring, logs, traces, and observability.
- Reliability, incident diagnosis, and production troubleshooting.
- Deployment security and secret handling.

**Target capability:** Create reliable delivery pipelines, deploy applications, monitor services, and diagnose production failures.

## 5.26 Cryptography and Applied Information Security

**Purpose:** Teach the mathematical and engineering principles used to protect data, identities, and communications.

**Coverage:**
- Symmetric and asymmetric cryptography.
- Hash functions and message authentication.
- Digital signatures and key exchange.
- Public-key infrastructure and certificates.
- TLS and secure protocol concepts.
- Password hashing and key derivation.
- Secure random-number generation.
- Key lifecycle and secrets management.
- Cryptographic implementation flaws and side channels.
- Post-quantum cryptography fundamentals.

**Target capability:** Understand cryptographic mechanisms, select appropriate security controls, identify implementation mistakes, and use established cryptographic libraries safely.

## 5.27 Technical Documentation and Knowledge Management

**Purpose:** Teach MINK to interpret, create, organize, and maintain technical knowledge.

**Coverage:**
- API references and software documentation.
- System specifications and architecture records.
- Installation, configuration, and troubleshooting guides.
- Research notes, technical tutorials, and operational runbooks.
- Markdown and structured technical writing.
- Knowledge bases, version control, and information retrieval.
- Documentation reviews, accuracy, and maintenance.

**Target capability:** Produce clear and accurate technical documentation and retrieve relevant information from large technical knowledge collections.

---

# 6. Cross-Domain Capabilities

The following capabilities must be developed and evaluated across multiple domains rather than treated as isolated subject areas.

| Capability | Required behavior |
|---|---|
| Technical reasoning | Analyze unfamiliar technical problems and develop justified solutions. |
| Code reasoning | Trace code behavior, identify defects, and explain program logic. |
| Systems reasoning | Understand dependencies and interactions between components. |
| Mathematical reasoning | Derive, calculate, and verify results. |
| Research reasoning | Compare evidence, evaluate sources, and communicate uncertainty. |
| Tool use | Choose and use appropriate tools within granted permissions. |
| Task planning | Decompose complex objectives into verifiable steps. |
| State management | Preserve relevant progress and task context through an external execution environment. |
| Verification | Test whether outputs and actions are correct. |
| Recovery | Diagnose failures, restore valid state, and verify recovery. |
| Technical communication | Explain findings clearly and precisely. |
| Safety and authorization | Respect permissions, privacy, and legal boundaries. |

A distinction must be maintained between **knowledge** and **execution**. For example, explaining Git is not the same as safely modifying a repository; describing Linux is not the same as administering a running system; and explaining a security vulnerability is not the same as reproducing it in an authorized lab. Evaluation must test both where practical.

---

# 7. Dataset Strategy and Corpus Requirements

## 7.1 Dataset philosophy

MINK's dataset should prioritize technical depth, correctness, diversity of problem types, and clear provenance. The project should not optimize raw token count at the expense of quality.

Every source should be assessed for:

- Relevance to one or more MINK domains.
- Technical accuracy and depth.
- Originality and uniqueness.
- Publication or revision date where relevant.
- Licensing and permitted use.
- Provenance and source traceability.
- Presence of personal data, credentials, secrets, or other sensitive material.
- Duplication against existing corpus material.
- Suitability for the intended training objective.

## 7.2 Dataset material categories

The corpus should contain a balanced range of material types:

1. **Reference material:** official documentation, standards, specifications, manuals, and high-quality textbooks where licensing permits.
2. **Source code:** high-quality repositories, libraries, utilities, build files, tests, and examples with traceable licenses.
3. **Technical explanations:** tutorials, engineering articles, technical notes, and educational explanations.
4. **Research material:** computational research papers, methods, reproducible experiments, and scientific software documentation.
5. **Problem-solving material:** programming problems, mathematical exercises, debugging cases, and worked solutions.
6. **Operational workflows:** command-line sequences, system administration tasks, deployment procedures, and repository workflows.
7. **Security material:** authorized labs, vulnerability write-ups, defensive detections, forensic case studies, and remediation examples.
8. **Failure and recovery material:** broken code, failed commands, incorrect configurations, diagnostic reasoning, and verified recovery procedures.
9. **Professional deliverables:** specifications, technical reports, project documentation, and engineering decision records.

## 7.3 Source acquisition and approval

Datasets should be acquired from sources with clear provenance and permitted usage. Candidate sources should be assessed before inclusion. A source should not be accepted merely because it is popular, large, or easy to download.

Maintain a source register recording at minimum:

- Source name and URL or repository identifier.
- Owner or publisher.
- License and relevant usage terms.
- Date accessed or version acquired.
- Domain and subdomain tags.
- Approximate raw size and token count.
- Quality assessment and approval status.
- Processing and deduplication status.
- Exclusion reasons, if rejected.

## 7.4 Cleaning and filtering

Before training, the processing pipeline should:

- Remove corrupted, unreadable, irrelevant, and malformed records.
- Normalize encoding and line endings where appropriate.
- Preserve code indentation, whitespace, and syntax-sensitive content.
- Remove or quarantine credentials, API keys, private keys, passwords, access tokens, and other secrets.
- Detect and remove or appropriately handle personal data.
- Exclude material whose license or provenance does not permit the planned use.
- Filter spam, SEO pages, low-quality generated text, and scraped navigation clutter.
- Preserve source metadata separately from training text.

## 7.5 Deduplication

Deduplication must occur at multiple levels:

- Exact duplicate files and records.
- Normalized exact duplicates.
- Near-duplicate paragraphs and documents.
- Repeated code blocks and copied repository files.
- Cross-source duplication.
- Global duplication across the full candidate corpus.

Deduplication reports should distinguish removed duplicates from retained unique material. The final unique-token count should only be reported after global processing and should state the counting tokenizer or method.

## 7.6 Domain tagging and balance

Every dataset item should be assigned one or more domain labels. Where possible, records should also include language, format, source, difficulty, freshness, task type, and quality metadata.

Domain proportions should be set using measured corpus availability and evaluation results. The project should retain a strong cybersecurity specialization while ensuring that programming, operating systems, computer science, mathematics, software engineering, and execution skills receive sufficient coverage. Do not adopt a percentage allocation merely because it looks balanced on paper; validate it against actual model performance.

## 7.7 Training and evaluation separation

Evaluation material must be separated from training data. The project should use:

- Training data for parameter updates.
- Validation data for progress monitoring and model-selection decisions.
- Held-out test data for final capability measurement.
- Private or newly created challenge tasks where possible to reduce benchmark contamination.

Repository tasks, code examples, papers, and benchmark answers used for evaluation should not accidentally leak into the training corpus.

## 7.8 Dataset versioning

Each corpus release should have:

- A version identifier.
- A source manifest.
- Processing scripts and configuration.
- Deduplication reports.
- Token-count report.
- License and governance report.
- Domain-distribution report.
- Checksums or equivalent integrity records.

The exact corpus used for each model run must be recoverable.

---

# 8. Training Methodology

## 8.1 Training from random initialization

MINK AI will be trained from 100% random initialization. No pretrained model checkpoint or pretrained model weights will be used to initialize the model.

Training will use a curated tokenized corpus assembled from the approved MINK dataset. The model will learn from the corpus through a self-supervised language-model training process. The training pipeline, configuration, software versions, datasets, and checkpoints must be versioned and documented.

## 8.2 High-level training sequence

### Stage 1 — Corpus preparation

- Complete source review and licensing checks.
- Clean, normalize, classify, and deduplicate candidate data.
- Remove secrets and inappropriate personal data.
- Establish global corpus statistics and domain distribution.
- Create reproducible training, validation, and held-out evaluation splits.

### Stage 2 — Tokenizer preparation

- Prepare a tokenizer suitable for technical English, source code, terminal commands, assembly, mathematical notation, and web technologies.
- Test how identifiers, punctuation, indentation, code symbols, whitespace, and uncommon technical terms are represented.
- Measure tokenization efficiency across all target languages and domains.
- Freeze and version the tokenizer before the primary training run so token counts and checkpoints remain interpretable.

### Stage 3 — AMD environment validation

- Provision the approved AMD GPU environment only after access and billing terms are confirmed.
- Verify GPU visibility, driver and ROCm versions, framework compatibility, storage, and available memory.
- Run small correctness tests and short training benchmarks.
- Test checkpoint saving, restoration, and data-loader throughput.
- Resolve compatibility and performance problems before beginning a long run.

### Stage 4 — Short pilot runs

- Train small pilot configurations from random initialization.
- Confirm that loss decreases as expected.
- Check for numerical instability, memory errors, data corruption, and software faults.
- Compare throughput and memory use across relevant settings.
- Verify that a saved checkpoint can be restored and training can continue accurately.

### Stage 5 — Main pretraining

- Start the selected MINK model variant from random initialization.
- Train on the approved and versioned corpus.
- Record training loss, validation loss, throughput, GPU utilization, memory, and learning progress.
- Save checkpoints at planned intervals.
- Maintain logs that connect every checkpoint to its source code, configuration, corpus version, and tokenizer version.

### Stage 6 — Evaluation during training

At regular intervals, evaluate the model on held-out tasks covering:

- Code generation and debugging.
- Code comprehension and language-specific correctness.
- Terminal command construction and shell scripting.
- Operating-system and systems knowledge.
- Assembly and low-level reasoning.
- Cybersecurity knowledge and authorized lab reasoning.
- Mathematical problem solving.
- Computational research and scientific code understanding.
- Repository maintenance and multi-file changes.
- Technical English and documentation comprehension.

The purpose is to measure whether more training is improving useful capabilities, not merely reducing training loss.

### Stage 7 — Targeted post-training, if justified

After the base model has been evaluated, a separate targeted training stage may be considered for instruction following, task execution patterns, structured responses, coding workflows, and safety behavior. This stage should only proceed with high-quality curated data and clear evaluation criteria. It is not a substitute for strong base pretraining.

### Stage 8 — Packaging and deployment evaluation

- Test inference correctness and memory consumption.
- Measure latency and throughput on intended deployment hardware.
- Evaluate model quality after any quantization or compression.
- Preserve an unmodified reference checkpoint.
- Document any quality changes caused by packaging or optimization.

## 8.3 Checkpointing and interruption recovery

Long training runs must be designed for recoverability. The training process should:

- Save model and optimizer state at planned intervals.
- Record the current data position and training step.
- Write logs and checkpoints to persistent storage.
- Use atomic or otherwise corruption-resistant checkpoint procedures where possible.
- Test restoration before relying on it.
- Keep at least one known-good checkpoint separate from the newest in-progress checkpoint.
- Verify checkpoint integrity after upload or transfer.

A GPU instance should not be treated as permanent storage. Important data and checkpoints should be copied to durable storage, with checksums and restore tests.

## 8.4 Training efficiency

Efficiency work should be evidence-driven. Measure:

- Tokens processed per second.
- GPU utilization and memory utilization.
- Data-loader throughput and storage bottlenecks.
- Checkpoint time and recovery cost.
- Validation improvement per unit of compute.
- Cost per useful training token or per measurable evaluation gain.

Do not infer full-run duration directly from theoretical GPU specifications or from a single short benchmark. Run representative pilot measurements on the actual AMD software and hardware environment first.

---

# 9. Training Infrastructure: AMD Instinct GPUs

## 9.1 Intended training location

The planned training environment is the **AMD Developer Cloud**, accessed through its third-party cloud infrastructure. The initial target is a single **AMD Instinct MI300X GPU instance**.

The project is not currently claiming that this hardware has been provisioned or that training has begun. Access and credit approval must be confirmed first.

## 9.2 Planned single-GPU configuration

AMD's current Developer Cloud page lists the following small configuration for one MI300X GPU:

| Resource | Listed configuration |
|---|---:|
| GPU | 1 × AMD Instinct MI300X |
| GPU memory | 192 GB HBM3 |
| vCPUs | 20 |
| System memory | 240 GB |
| Boot disk | 720 GB NVMe |
| Scratch disk | 5 TB NVMe |

AMD also lists the MI300X accelerator with 192 GB of HBM3 memory and up to 5.3 TB/s peak theoretical memory bandwidth. These are hardware specifications, not a guarantee of a particular MINK training speed. Actual throughput will depend on the software stack, workload, batch and sequence settings, data pipeline, and implementation. See AMD's [Developer Cloud configuration](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html) and [MI300X specifications](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html).

## 9.3 AMD software environment

The intended GPU software stack is:

- Linux-based cloud environment.
- AMD ROCm software stack.
- A PyTorch build compatible with the installed ROCm version.
- AMD-compatible containers where useful.
- Python-based training and data tooling.
- Versioned dependencies and environment configuration.
- Monitoring, logging, and checkpoint utilities.

AMD describes Developer Cloud as providing access to MI300X hardware and ROCm documentation. Its cloud page also describes preloaded containers and a browser-based Jupyter environment. Actual image availability and versions must be checked when the instance is provisioned.

## 9.4 Why the MI300X is the target

The MI300X's 192 GB of GPU memory provides a substantially larger single-device memory capacity than the project's previous two-T4 experimentation environment. This creates more room for model state, gradients, optimizer state, activations, and larger training configurations, subject to the exact training setup.

High memory capacity does not, by itself, guarantee a fast or inexpensive run. Software compatibility, kernels, data throughput, and measured utilization remain critical.

## 9.5 Access and credit status

The current project status is:

- A request for a **one-GPU limit increase** has been submitted.
- Approval has not been confirmed in this specification.
- AMD Developer Cloud credit approval, activation, and available balance must be checked separately in the account and confirmation email.
- No GPU instance should be launched until the credit and billing terms are understood.

The project previously observed a dashboard price of **US$1.99 per GPU-hour** for the single MI300X option. Treat this as a dashboard snapshot, not a guaranteed current rate. Recheck the actual provider price and all storage, networking, volume, backup, and other charges before creating an instance.

## 9.6 AMD credit terms require confirmation

AMD's current MI300X Developer Cloud page advertises **US$100 in complimentary credits** and says credits generally expire 30 days after activation, unless the confirmation email states otherwise. However, AMD's broader AI & HPC Cloud Access FAQ still contains an older description of 25 complimentary hours or approximately US$50, with a 10-day expiry. These AMD pages are inconsistent.

Therefore:

1. Treat the actual credit approval email and account balance as authoritative for the specific award.
2. Confirm the amount, eligible GPU, activation method, and expiry date.
3. Confirm whether a payment card is required.
4. Confirm whether any automatic billing can begin when credits are exhausted.
5. Do not launch an instance unless the maximum possible charge and shutdown/destruction procedure are understood.

AMD also states that powered-off GPU instances can continue to incur charges because reserved resources remain allocated, and that charges continue until the instance is destroyed. If a payment method is attached, AMD's current FAQ says it may be charged when credits are exhausted. Consequently, powering off alone must not be assumed to stop billing. See AMD's [Developer Cloud FAQ](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html).

## 9.7 Storage and checkpoint strategy

The boot disk and scratch disk should be used deliberately:

- Keep the operating system, software environment, and essential configuration on the boot disk.
- Use scratch storage for temporary datasets, preprocessed shards, caches, and active training data.
- Maintain independent durable copies of source data, manifests, logs, and important checkpoints.
- Do not assume AMD complimentary credits cover attached storage, object storage, or backups; check the actual terms.
- Before ending an instance, verify that all valuable data has been exported and checked.

## 9.8 Compute access is a project dependency

The training schedule depends on approved access and affordable usable GPU time. AMD approval is not guaranteed. If access or credits are denied, the project must reassess the compute plan rather than assume the GPU is available or incur unplanned pay-as-you-go charges.

---

# 10. Evaluation and Quality Assurance

## 10.1 Evaluation principle

MINK should be evaluated on measurable performance, not broad claims about intelligence. Each primary domain needs its own evaluation set, and important capabilities should also be tested through integrated tasks that require multiple domains.

## 10.2 Domain-specific evaluation

| Domain | Example evaluation tasks |
|---|---|
| Programming | Generate code, explain code, fix bugs, write tests, and pass execution-based checks. |
| Assembly | Explain instructions, trace register and stack state, interpret calling conventions, and analyze controlled binaries. |
| HTML/CSS | Build and repair valid pages, explain browser behavior, and identify frontend security issues. |
| Operating systems | Diagnose permissions, process, memory, filesystem, and service problems. |
| Terminal commands | Construct command sequences, explain side effects, and complete sandboxed workflows. |
| Computer science | Solve algorithmic, data-structure, logic, and complexity problems. |
| Cybersecurity | Analyze authorized lab scenarios, explain vulnerabilities, and recommend tested mitigations. |
| Software engineering | Design modules, review code, write tests, and improve maintainability. |
| Repository maintenance | Make multi-file changes, resolve conflicts, run project tests, and create coherent patches. |
| Computational research | Interpret computational papers, process datasets, implement methods, and validate results. |
| Mathematics | Solve problems with correct derivations and numerical checks. |
| Long-horizon execution | Complete multi-stage tasks with checkpoints and explicit acceptance criteria. |
| Recovery | Diagnose injected failures, restore valid state, and verify the repair. |
| Technical English | Interpret specifications and produce precise technical documents. |

## 10.3 Integrated evaluations

Examples of cross-domain tasks include:

- Investigate a software bug, trace it through the operating system, modify the repository, run tests, and document the fix.
- Analyze an assembly-level behavior, connect it to source code, identify a security weakness in an authorized lab, and recommend mitigation.
- Build a reproducible computational analysis pipeline, validate its numerical output, and write a research report.
- Diagnose a failed deployment, inspect logs and infrastructure configuration, recover service, and document the incident.
- Complete a multi-stage repository task while preserving state across interruption and verifying final acceptance criteria.

## 10.4 Evaluation reporting

Each evaluation report should state:

- Dataset or benchmark version.
- Task definition and scoring method.
- Whether tools or execution environments were allowed.
- Number of examples and sampling method.
- Accuracy, pass rate, or relevant quantitative metric.
- Failure categories and representative errors.
- Comparison with the previous checkpoint.
- Known limitations and possible contamination.

---

# 11. Safety, Security, Licensing, and Data Governance

## 11.1 Legal and ethical data use

Only use data that can be lawfully acquired and used for the intended project. Preserve license information and source provenance. Do not treat public accessibility as automatic permission to use a dataset for every purpose.

## 11.2 Personal data and secrets

The pipeline must detect and remove or quarantine:

- Passwords and authentication tokens.
- API keys and cloud credentials.
- Private keys and certificates containing secrets.
- Personal contact details and sensitive personal records.
- Private repository material without authorization.
- Confidential logs, dumps, or configuration files.

## 11.3 Cybersecurity content boundaries

MINK's cybersecurity corpus should be technically serious and include both offensive-security understanding and defensive expertise. However, practical offensive content should be grounded in authorized testing, isolated labs, owned systems, defensive research, and responsible disclosure.

The project should not collect stolen credentials, private data dumps, unauthorized access material, or instructions whose purpose is to compromise real third-party systems. Malware samples and exploit artifacts, where included for analysis, must be handled in controlled environments and in accordance with law and source terms.

## 11.4 Dataset integrity

Preserve the original source records and processing logs separately from the final training shards. Every transformation should be reproducible. If a source is later found to be unsuitable, the project should be able to identify and remove the affected material from future corpus versions.

## 11.5 Model behavior and uncertainty

Evaluation and post-training should reward the model for:

- Distinguishing verified facts from assumptions.
- Asking for missing authorization or context when necessary.
- Acknowledging uncertainty.
- Avoiding fabricated commands, outputs, citations, and test results.
- Recommending backups before risky system operations.
- Verifying changes rather than claiming success without evidence.

---

# 12. Project Phases and Milestones

## Phase 1 — Scope and project governance

- Freeze the master domain taxonomy.
- Maintain the list of target programming languages and web technologies.
- Define data-quality, licensing, privacy, and security requirements.
- Create the source register and corpus versioning rules.

## Phase 2 — Dataset acquisition

- Research candidate datasets by domain and subdomain.
- Prioritize authoritative, technically deep, and legally usable sources.
- Acquire and assess sources in controlled batches.
- Record exact provenance and license information.

## Phase 3 — Corpus processing

- Normalize and clean source material.
- Remove secrets and inappropriate personal data.
- Run exact and near-deduplication.
- Tag material by domain, language, format, and task type.
- Produce reliable token-count and domain-distribution reports.

## Phase 4 — Training pipeline validation

- Prepare and test the tokenizer.
- Validate the AMD ROCm and PyTorch environment.
- Benchmark data loading and GPU execution.
- Test checkpointing and restoration.
- Complete short pilot runs.

## Phase 5 — Initial pretraining

- Start the selected size variant from random initialization.
- Use the approved and versioned corpus.
- Monitor loss, validation, utilization, and data quality.
- Save and verify checkpoints.

## Phase 6 — Capability evaluation

- Run domain-specific and integrated evaluations.
- Identify weak domains and repeated error patterns.
- Compare performance across checkpoints.
- Decide whether more data or more training is justified.

## Phase 7 — Targeted improvement

- Improve the weakest high-priority domains.
- Add carefully selected data or task examples.
- Consider targeted post-training only where evaluations show a need.
- Re-evaluate for regressions and gains.

## Phase 8 — Release and deployment testing

- Prepare a documented model artifact.
- Test inference and resource use.
- Verify output quality after any optimization.
- Publish model, data, and evaluation information only where licensing and project policy permit.

---

# 13. Current Project Status

This section records known project status as of **29 November 2026**. It must be updated when approvals, corpus measurements, or hardware availability change.

| Area | Current status |
|---|---|
| Project name | MINK AI |
| Project type | Compact technical LLM |
| Initial parameter range | 300M–750M |
| Training initialization | 100% random initialization |
| Target technical scope | 27 primary domains |
| Programming scope | 12 programming/low-level languages plus HTML and CSS |
| Scientific research scope | Computational biology, computational physics, computational chemistry, and shared computational research methods only |
| Planned GPU provider | AMD Developer Cloud |
| Initial GPU target | 1 × AMD Instinct MI300X |
| GPU access request | One-GPU limit increase request submitted; approval not yet confirmed here |
| AMD cloud credits | Approval, amount, activation, expiry, and balance require confirmation |
| GPU instance | Not confirmed as created or running |
| Training status | No AMD training run is recorded as started |
| Corpus status | Dataset acquisition and consolidation remain in progress; any raw or provisional token count must not be described as globally unique before final deduplication |

The project should keep this table current rather than allowing old estimates or pending applications to be mistaken for completed work.

---

# 14. Success Criteria

MINK AI should be considered successful when it demonstrates measurable, repeatable competence in its intended scope—not merely when training finishes or a target token count is reached.

The key criteria are:

1. **From-scratch provenance:** the model is demonstrably trained from random initialization using versioned project data and training code.
2. **Corpus integrity:** source licenses, data provenance, filtering, deduplication, and token counts are documented.
3. **Programming competence:** the model can generate, explain, debug, and test code across its target languages and web technologies.
4. **Systems competence:** it can reason about operating systems, command-line environments, networks, and infrastructure.
5. **Cybersecurity competence:** it can analyze authorized security scenarios, understand vulnerabilities, and provide defensible mitigation guidance.
6. **Engineering competence:** it can work with real repositories, tests, dependencies, and technical documentation.
7. **Computational research competence:** it can understand and implement computational methods in biology, physics, and chemistry without requiring broad non-computational science coverage.
8. **Mathematical competence:** it can solve and verify relevant computational mathematics problems.
9. **Execution reliability:** it can plan multi-stage tasks, track state through an execution environment, and verify completion.
10. **Recovery competence:** it can diagnose failures and restore a valid state in tested workflows.
11. **Efficiency:** the model is usable within its intended inference resource constraints, with quality measured after any compression or optimization.
12. **Honest behavior:** it does not invent test results, citations, command outputs, or successful actions.

---

# 15. Reference Links

The following official resources are useful for the AMD training environment and relevant technical standards. Availability, specifications, and program terms should be rechecked before use.

## AMD infrastructure

- [AMD Developer Cloud](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html)
- [AMD AI & HPC Cloud Access comparison and FAQ](https://www.amd.com/en/developer/resources/cloud-access.html)
- [AMD AI Developer Program](https://developer.amd.com/ai-developer-program/)
- [AMD Instinct MI300X product specifications](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html)
- [AMD ROCm documentation](https://rocm.docs.amd.com/)
- [AMD ROCm AI Developer Hub](https://rocm.docs.amd.com/projects/)

## Cybersecurity and engineering references

- [NIST NICE Framework Resource Center](https://www.nist.gov/itl/applied-cybersecurity/nice/nice-framework-resource-center)
- [MITRE ATT&CK](https://attack.mitre.org/)
- [OWASP Web Security Testing Guide](https://owasp.org/www-project-web-security-testing-guide/)
- [OWASP Top 10](https://owasp.org/www-project-top-ten/)
- [CVE Program](https://www.cve.org/)

---

## Project Statement

**MINK AI is a compact language-model research project focused on technical intelligence: programming, systems, cybersecurity, engineering, computational science, mathematics, and reliable technical execution. It will be trained from random initialization using a carefully curated and deduplicated corpus, with the initial training environment intended to be one AMD Instinct MI300X GPU through AMD Developer Cloud, subject to access approval and confirmed credit and billing terms.**
