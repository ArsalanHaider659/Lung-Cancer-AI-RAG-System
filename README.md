# RAG-Enhanced Lung Cancer Detection System

**Institution:** Institute of Management Sciences (IMSciences), Peshawar, Pakistan  
**Program:** BS Data Science, 5th Semester  
**Course:** Professional Practices / Semester Project Management  
**Instructor:** Dr. Arbab Waseem Abbas  
**Team:** Arsalan Haider and Malik Ebbad Shah

## Project overview

This semester research project proposes a system for classifying lung histopathology images and producing evidence-grounded explanations. The planned classifier uses EfficientNetB3 on the LC25000 dataset to distinguish normal lung tissue, lung adenocarcinoma, and lung squamous cell carcinoma. A Retrieval-Augmented Generation (RAG) component is intended to retrieve relevant passages from a curated medical knowledge base to support explanations.

**Project status:** Planning and organization. The repository and Project board do not imply that model implementation, training, or experiments are complete.

## Problem statement

Histopathology image analysis is specialized work. A research prototype can help explore image classification and explainability, but predictions need context and careful evaluation. This project will investigate whether a CNN, explainability visualizations, and retrieval-grounded text can be combined into an educational decision-support workflow while clearly communicating limitations.

## Research objectives

- Review prior work on lung histopathology classification, explainable AI, and medical RAG.
- Study LC25000 and define a reproducible data preparation and evaluation plan.
- Plan an EfficientNetB3 classifier for the three stated classes.
- Investigate Grad-CAM or another suitable method for visual explanations.
- Design a retrieval pipeline using curated medical sources, embeddings, and Qdrant.
- Evaluate classification performance, explanation quality, and system limitations.

## Dataset

The planned dataset is **LC25000**. Before use, the team will verify its source, terms of use, class organization, and suitability for the research question. Planned classes are normal lung tissue, lung adenocarcinoma, and lung squamous cell carcinoma. Dataset handling and evaluation splits will be documented to reduce leakage and support reproducibility.

## Proposed methodology

1. Review literature, define the research gap, and finalize a protocol.
2. Inspect and organize the dataset; plan preprocessing, augmentation, and train/validation/test splits.
3. Plan and evaluate an EfficientNetB3 classifier using appropriate classification metrics.
4. Investigate Grad-CAM or a suitable alternative for model interpretability.
5. Curate trusted medical references, process documents, generate embeddings, and build retrieval with Qdrant and an LLM.
6. Plan FastAPI integration and evaluate system behavior, explanation quality, and limitations.

These are proposed activities, not claims of completed implementation or results.

## Planned technology stack

- Python and an EfficientNetB3 CNN implementation
- LC25000 histopathology image dataset
- Grad-CAM or another suitable explainability method
- Medical knowledge sources, text embeddings, Qdrant, and LLM integration
- FastAPI backend
- GitHub Issues, Milestones, and Projects for planning and collaboration

Specific libraries, model checkpoints, data sources, and LLM choices will be recorded after the team verifies and approves them.

## Project phases

1. **Research and Planning** - literature review, research gap, dataset study, methodology, and stack selection.
2. **Data Preprocessing and CNN Development** - data organization, preprocessing, augmentation, splits, EfficientNetB3 planning, training, and validation.
3. **RAG Pipeline Development** - medical sources, document processing, embeddings, Qdrant, retrieval, LLM integration, and explanation quality tests.
4. **System Integration and Web Deployment** - FastAPI design, image validation, CNN and explainability integration, RAG, interface planning, and system testing.
5. **Evaluation, Documentation and Submission** - model and explanation evaluation, error analysis, final report, documentation, presentation, review, and submission.

The five phases are a proposed 16-week academic plan. The separate immediate planning target supplied by the team is **December 31, 2026**; phase dates will be refined once the semester start and current progress are confirmed.

## Expected outcomes

- A documented and reproducible research methodology.
- An evaluated prototype for three-class lung histopathology classification.
- Visual explanations and retrieval-grounded contextual responses, subject to evaluation.
- A final report describing results, limitations, and future work.

This is an educational research prototype, not a medical device or substitute for professional medical diagnosis. It must not be used to make clinical decisions.

## Project management

Work is tracked in the private GitHub Project **RAG-Enhanced Lung Cancer Detection System**. Issues describe deliverables and acceptance criteria; milestones group work into the five phases; Priority, Status, Assignees, Start date, and Target date fields help coordinate ownership and schedule. See [Project Management Guide](docs/PROJECT_MANAGEMENT.md) for the team workflow and board conventions.

Planned work remains open until it is completed, reviewed by the other team member, and its acceptance criteria are met.