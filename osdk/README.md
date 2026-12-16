<!-- Auto-generated from osdk/ontology.mts + osdk/ontology.oac.kotoba. Do not hand-edit. -->
# com-junkawasaki/moex — Palantir OSDK & Kotoba OaC

- **Ontology RID**: `ri.ontology.main.ontology.com-junkawasaki-moex-v1`
- **Display Name**: MoEx Distributed Inference Ontology
- **Verification State**: `hypothesis`
- **Canonical Interface**: `gov.DomainGovernedArtifact` (zero local interface duplication)
- **Canonical Parent Target**: `oac.SekaiShushuDomain`
- **Cross-Ontology Links (2)**: `moexDistributedInferenceToRepositoryAnchor` -> `gov.RepositoryAnchor`, `moexDistributedInferenceToCanonicalParent` -> `oac.SekaiShushuDomain`
- **Indexed Markdown Artifacts**: 1 (`osdk/docs-manifest.oac.kotoba`)

## Local ObjectTypes (6)
- `MoExModel` (PK: `entityId`) — A Mixture-of-Experts model artifact that is disaggregated into hub and worker components for browser-based inference.
- `InferenceHub` (PK: `entityId`) — The hub component that executes attention, layer norms, router, embeddings, and LM head — the shared-parameter portion of the model.
- `ExpertWorker` (PK: `entityId`) — A browser tab running WebGPU compute shaders for expert FFN blocks, holding quantized expert parameters.
- `TransportSession` (PK: `entityId`) — A binary transport session over WebSocket connecting the hub to expert workers for inference dispatch.
- `DispatchPolicy` (PK: `entityId`) — A hedged dispatch policy governing how expert FFN requests are routed to workers for tail-latency mitigation.
- `ResearchArtifact` (PK: `entityId`) — A research artifact such as the arXiv paper, bibliography, or documentation associated with the MoEx system.
