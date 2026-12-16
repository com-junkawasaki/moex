import {
  type InterfaceType,
  type ObjectType,
  OntologyEntityTypeEnum,
  defineCreateObjectAction,
  defineLink,
  defineObject,
  importOntologyEntity,
  importSharedPropertyType,
} from "@osdk/maker";

const str = () => ({ type: "string" as const });
const int = () => ({ type: "integer" as const });
const dbl = () => ({ type: "double" as const });
const bool = () => ({ type: "boolean" as const });
const ts = () => ({ type: "timestamp" as const });

const oneOf = (values: readonly string[]) => ({
  type: "oneOf" as const,
  oneOf: values.map((value) => ({
    label: value,
    value: { type: "string" as const, string: value },
  })),
});

const reqStr = () => ({ customParameterType: "string" as const, required: true });
const reqInt = () => ({ customParameterType: "integer" as const, required: true });
const reqDbl = () => ({ customParameterType: "double" as const, required: true });
const reqBool = () => ({ customParameterType: "boolean" as const, required: true });
const reqTs = () => ({ customParameterType: "timestamp" as const, required: true });
const reqChoice = (values: readonly string[]) => ({
  customParameterType: "string" as const,
  required: true,
  allowedValues: oneOf(values),
});

// Canonical SharedPropertyTypes imported from com-junkawasaki/west-manifest governance-core (zero local duplication)
export const sptValidationDigest = importSharedPropertyType({
  apiName: "validationDigest",
  packageName: "gov",
  typeHint: "string",
});
export const sptExecutionMode = importSharedPropertyType({
  apiName: "executionMode",
  packageName: "gov",
  typeHint: "string",
});
export const sptEgressPermitted = importSharedPropertyType({
  apiName: "egressPermitted",
  packageName: "gov",
  typeHint: "boolean",
});
export const sptGovernanceStatus = importSharedPropertyType({
  apiName: "governanceStatus",
  packageName: "gov",
  typeHint: "string",
});

// Canonical InterfaceType imported from west-manifest.governance-core
export const extDomainGovernedArtifact = {
  __type: OntologyEntityTypeEnum.INTERFACE_TYPE,
  apiName: "gov.DomainGovernedArtifact",
  displayMetadata: {
    displayName: "DomainGovernedArtifact",
    description: "Canonical governed artifact interface imported from west-manifest governance-core.",
  },
  status: { type: "active" as const },
  extendsInterfaces: [],
  links: [],
  propertiesV2: {
    "gov.validationDigest": { required: true, sharedPropertyType: sptValidationDigest },
    "gov.executionMode": { required: true, sharedPropertyType: sptExecutionMode },
    "gov.egressPermitted": { required: true, sharedPropertyType: sptEgressPermitted },
    "gov.governanceStatus": { required: true, sharedPropertyType: sptGovernanceStatus },
  },
  propertiesV3: {
    "gov.validationDigest": { required: true, sharedPropertyType: sptValidationDigest },
    "gov.executionMode": { required: true, sharedPropertyType: sptExecutionMode },
    "gov.egressPermitted": { required: true, sharedPropertyType: sptEgressPermitted },
    "gov.governanceStatus": { required: true, sharedPropertyType: sptGovernanceStatus },
  },
} as const;
importOntologyEntity(extDomainGovernedArtifact as unknown as Parameters<typeof importOntologyEntity>[0]);

// Canonical parent ObjectTypes imported for cross-ontology defineLink
export const extRepositoryAnchor = {
  __type: OntologyEntityTypeEnum.OBJECT_TYPE,
  apiName: "gov.RepositoryAnchor",
  displayName: "Repository Anchor",
  pluralDisplayName: "Repository Anchors",
  primaryKeyPropertyApiName: "repoId",
  titlePropertyApiName: "repoId",
  properties: [
    { apiName: "repoId", type: "string", displayName: "Repository ID" },
    { apiName: "org", type: "string", displayName: "Owned Organization" },
    { apiName: "verificationState", type: "string", displayName: "Verification State" },
  ],
} as const;
importOntologyEntity(extRepositoryAnchor as unknown as Parameters<typeof importOntologyEntity>[0]);

export const extCanonicalParent = {
  __type: OntologyEntityTypeEnum.OBJECT_TYPE,
  apiName: "oac.SekaiShushuDomain",
  displayName: "Sekai Shushu Domain",
  pluralDisplayName: "Sekai Shushu Domains",
  primaryKeyPropertyApiName: "domainId",
  titlePropertyApiName: "domainId",
  properties: [
    { apiName: "domainId", type: "string", displayName: "Canonical Parent ID" },
    { apiName: "canonicalCode", type: "string", displayName: "Canonical Code" },
  ],
} as const;
importOntologyEntity(extCanonicalParent as unknown as Parameters<typeof importOntologyEntity>[0]);

const interfaceMapping = [
  {
    implements: extDomainGovernedArtifact as unknown as InterfaceType,
    propertyMapping: [
      { interfaceProperty: "gov.validationDigest", mapsTo: "validationDigest" },
      { interfaceProperty: "gov.executionMode", mapsTo: "executionMode" },
      { interfaceProperty: "gov.egressPermitted", mapsTo: "egressPermitted" },
      { interfaceProperty: "gov.governanceStatus", mapsTo: "governanceStatus" },
    ],
  },
];

export const objMoExModel = defineObject({
  apiName: "MoExModel",
  displayName: "MoE Language Model",
  pluralDisplayName: "MoE Language Models",
  description: "A Mixture-of-Experts model artifact that is disaggregated into hub and worker components for browser-based inference.",
  primaryKeyPropertyApiName: "entityId",
  titlePropertyApiName: "entityId",
  implementsInterfaces: interfaceMapping,
  properties: {
    entityId: str(),
    modelFamily: str(),
    modelVariant: str(),
    totalParamCount: int(),
    activeParamCount: int(),
    expertCount: int(),
    quantizationBits: int(),
    repositoryAnchorId: str(),
    canonicalTargetId: str(),
    ontologyVerificationState: str(),
    validationDigest: { type: "string" as const, sharedPropertyType: sptValidationDigest },
    executionMode: { type: "string" as const, sharedPropertyType: sptExecutionMode },
    egressPermitted: { type: "boolean" as const, sharedPropertyType: sptEgressPermitted },
    governanceStatus: { type: "string" as const, sharedPropertyType: sptGovernanceStatus },
    createdAt: ts(),
    updatedAt: ts(),
  },
});

export const objInferenceHub = defineObject({
  apiName: "InferenceHub",
  displayName: "Inference Hub",
  pluralDisplayName: "Inference Hubs",
  description: "The hub component that executes attention, layer norms, router, embeddings, and LM head — the shared-parameter portion of the model.",
  primaryKeyPropertyApiName: "entityId",
  titlePropertyApiName: "entityId",
  implementsInterfaces: interfaceMapping,
  properties: {
    entityId: str(),
    hubLabel: str(),
    sharedParamCount: int(),
    routerType: str(),
    attentionHeadCount: int(),
    layerNormCount: int(),
    isActive: bool(),
    repositoryAnchorId: str(),
    canonicalTargetId: str(),
    ontologyVerificationState: str(),
    validationDigest: { type: "string" as const, sharedPropertyType: sptValidationDigest },
    executionMode: { type: "string" as const, sharedPropertyType: sptExecutionMode },
    egressPermitted: { type: "boolean" as const, sharedPropertyType: sptEgressPermitted },
    governanceStatus: { type: "string" as const, sharedPropertyType: sptGovernanceStatus },
    createdAt: ts(),
    updatedAt: ts(),
  },
});

export const objExpertWorker = defineObject({
  apiName: "ExpertWorker",
  displayName: "Expert Worker",
  pluralDisplayName: "Expert Workers",
  description: "A browser tab running WebGPU compute shaders for expert FFN blocks, holding quantized expert parameters.",
  primaryKeyPropertyApiName: "entityId",
  titlePropertyApiName: "entityId",
  implementsInterfaces: interfaceMapping,
  properties: {
    entityId: str(),
    workerLabel: str(),
    expertParamCount: int(),
    gpuBackend: str(),
    computeShaderCount: int(),
    isConnected: bool(),
    lastPing: ts(),
    repositoryAnchorId: str(),
    canonicalTargetId: str(),
    ontologyVerificationState: str(),
    validationDigest: { type: "string" as const, sharedPropertyType: sptValidationDigest },
    executionMode: { type: "string" as const, sharedPropertyType: sptExecutionMode },
    egressPermitted: { type: "boolean" as const, sharedPropertyType: sptEgressPermitted },
    governanceStatus: { type: "string" as const, sharedPropertyType: sptGovernanceStatus },
    createdAt: ts(),
    updatedAt: ts(),
  },
});

export const objTransportSession = defineObject({
  apiName: "TransportSession",
  displayName: "Transport Session",
  pluralDisplayName: "Transport Sessions",
  description: "A binary transport session over WebSocket connecting the hub to expert workers for inference dispatch.",
  primaryKeyPropertyApiName: "entityId",
  titlePropertyApiName: "entityId",
  implementsInterfaces: interfaceMapping,
  properties: {
    entityId: str(),
    sessionLabel: str(),
    protocolVersion: str(),
    transportLatencyMs: dbl(),
    bytesSent: int(),
    bytesReceived: int(),
    isEstablished: bool(),
    repositoryAnchorId: str(),
    canonicalTargetId: str(),
    ontologyVerificationState: str(),
    validationDigest: { type: "string" as const, sharedPropertyType: sptValidationDigest },
    executionMode: { type: "string" as const, sharedPropertyType: sptExecutionMode },
    egressPermitted: { type: "boolean" as const, sharedPropertyType: sptEgressPermitted },
    governanceStatus: { type: "string" as const, sharedPropertyType: sptGovernanceStatus },
    createdAt: ts(),
    updatedAt: ts(),
  },
});

export const objDispatchPolicy = defineObject({
  apiName: "DispatchPolicy",
  displayName: "Dispatch Policy",
  pluralDisplayName: "Dispatch Policys",
  description: "A hedged dispatch policy governing how expert FFN requests are routed to workers for tail-latency mitigation.",
  primaryKeyPropertyApiName: "entityId",
  titlePropertyApiName: "entityId",
  implementsInterfaces: interfaceMapping,
  properties: {
    entityId: str(),
    policyLabel: str(),
    hedgingEnabled: bool(),
    hedgeThresholdMs: dbl(),
    maxConcurrentDispatches: int(),
    tailLatencyTargetMs: dbl(),
    isActive: bool(),
    repositoryAnchorId: str(),
    canonicalTargetId: str(),
    ontologyVerificationState: str(),
    validationDigest: { type: "string" as const, sharedPropertyType: sptValidationDigest },
    executionMode: { type: "string" as const, sharedPropertyType: sptExecutionMode },
    egressPermitted: { type: "boolean" as const, sharedPropertyType: sptEgressPermitted },
    governanceStatus: { type: "string" as const, sharedPropertyType: sptGovernanceStatus },
    createdAt: ts(),
    updatedAt: ts(),
  },
});

export const objResearchArtifact = defineObject({
  apiName: "ResearchArtifact",
  displayName: "Research Artifact",
  pluralDisplayName: "Research Artifacts",
  description: "A research artifact such as the arXiv paper, bibliography, or documentation associated with the MoEx system.",
  primaryKeyPropertyApiName: "entityId",
  titlePropertyApiName: "entityId",
  implementsInterfaces: interfaceMapping,
  properties: {
    entityId: str(),
    artifactLabel: str(),
    artifactType: str(),
    doi: str(),
    citationCount: int(),
    isPeerReviewed: bool(),
    publishedAt: ts(),
    repositoryAnchorId: str(),
    canonicalTargetId: str(),
    ontologyVerificationState: str(),
    validationDigest: { type: "string" as const, sharedPropertyType: sptValidationDigest },
    executionMode: { type: "string" as const, sharedPropertyType: sptExecutionMode },
    egressPermitted: { type: "boolean" as const, sharedPropertyType: sptEgressPermitted },
    governanceStatus: { type: "string" as const, sharedPropertyType: sptGovernanceStatus },
    createdAt: ts(),
    updatedAt: ts(),
  },
});

export const linkHostedModel = defineLink({
  apiName: "hostedModel",
  one: {
    object: objInferenceHub,
    metadata: {
      apiName: "hostedModels",
      displayName: "hostedModels",
      pluralDisplayName: "hostedModels",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objMoExModel,
    metadata: {
      apiName: "hostingHub",
      displayName: "hostingHub",
      pluralDisplayName: "hostingHub",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "entityId",
});

export const linkAssignedExpert = defineLink({
  apiName: "assignedExpert",
  one: {
    object: objInferenceHub,
    metadata: {
      apiName: "assignedWorkers",
      displayName: "assignedWorkers",
      pluralDisplayName: "assignedWorkers",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objExpertWorker,
    metadata: {
      apiName: "assignedHub",
      displayName: "assignedHub",
      pluralDisplayName: "assignedHub",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "entityId",
});

export const linkCarriedSession = defineLink({
  apiName: "carriedSession",
  one: {
    object: objInferenceHub,
    metadata: {
      apiName: "carriedSessions",
      displayName: "carriedSessions",
      pluralDisplayName: "carriedSessions",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objTransportSession,
    metadata: {
      apiName: "carryingHub",
      displayName: "carryingHub",
      pluralDisplayName: "carryingHub",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "entityId",
});

export const linkGovernedPolicy = defineLink({
  apiName: "governedPolicy",
  one: {
    object: objInferenceHub,
    metadata: {
      apiName: "governedPolicies",
      displayName: "governedPolicies",
      pluralDisplayName: "governedPolicies",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objDispatchPolicy,
    metadata: {
      apiName: "governingHub",
      displayName: "governingHub",
      pluralDisplayName: "governingHub",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "entityId",
});

export const linkDocumentedArtifact = defineLink({
  apiName: "documentedArtifact",
  one: {
    object: objMoExModel,
    metadata: {
      apiName: "documentedArtifacts",
      displayName: "documentedArtifacts",
      pluralDisplayName: "documentedArtifacts",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objResearchArtifact,
    metadata: {
      apiName: "documentingModel",
      displayName: "documentingModel",
      pluralDisplayName: "documentingModel",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "entityId",
});

export const linkToRepositoryAnchor = defineLink({
  apiName: "moexDistributedInferenceToRepositoryAnchor",
  one: {
    object: extRepositoryAnchor as unknown as ObjectType,
    metadata: {
      apiName: "moexDistributedInferenceGovernedRecords",
      displayName: "moexDistributedInferenceGovernedRecords",
      pluralDisplayName: "moexDistributedInferenceGovernedRecords",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objMoExModel,
    metadata: {
      apiName: "repositoryAnchor",
      displayName: "repositoryAnchor",
      pluralDisplayName: "repositoryAnchor",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "repositoryAnchorId",
});

export const linkToCanonicalParent = defineLink({
  apiName: "moexDistributedInferenceToCanonicalParent",
  one: {
    object: extCanonicalParent as unknown as ObjectType,
    metadata: {
      apiName: "moexDistributedInferenceDomainItems",
      displayName: "moexDistributedInferenceDomainItems",
      pluralDisplayName: "moexDistributedInferenceDomainItems",
      visibility: "NORMAL",
    },
  },
  toMany: {
    object: objMoExModel,
    metadata: {
      apiName: "canonicalDomain",
      displayName: "canonicalDomain",
      pluralDisplayName: "canonicalDomain",
      visibility: "NORMAL",
    },
  },
  manyForeignKeyProperty: "canonicalTargetId",
});

export const actionRegisterExpertWorker = defineCreateObjectAction({
  objectType: objExpertWorker,
  apiName: "register-expert-worker",
  displayName: "Register Expert Worker",
  description: "Register a new browser tab as an expert worker connected to the inference hub.",
  status: "active",
  parameterConfiguration: {
    entityId: reqStr(),
    workerLabel: reqStr(),
    expertParamCount: reqInt(),
    gpuBackend: reqStr(),
    egressPermitted: reqBool(),
    executionMode: reqChoice(["VALIDATE_ONLY", "VALIDATE_AND_EXECUTE"]),
    validationDigest: reqStr(),
    governanceStatus: reqChoice(["admitted", "passed", "recorded", "blocked"]),
    createdAt: reqTs(),
  },
});

export const actionActivateHedging = defineCreateObjectAction({
  objectType: objDispatchPolicy,
  apiName: "activate-hedging",
  displayName: "Activate Hedging",
  description: "Enable hedged dispatch on the policy to mitigate tail latency across expert workers.",
  status: "active",
  parameterConfiguration: {
    entityId: reqStr(),
    policyLabel: reqStr(),
    hedgingEnabled: reqBool(),
    hedgeThresholdMs: reqDbl(),
    egressPermitted: reqBool(),
    executionMode: reqChoice(["VALIDATE_ONLY", "VALIDATE_AND_EXECUTE"]),
    validationDigest: reqStr(),
    governanceStatus: reqChoice(["admitted", "passed", "recorded", "blocked"]),
    createdAt: reqTs(),
  },
});

export const actionEstablishTransport = defineCreateObjectAction({
  objectType: objTransportSession,
  apiName: "establish-transport",
  displayName: "Establish Transport Session",
  description: "Open a new binary WebSocket transport session between hub and workers.",
  status: "active",
  parameterConfiguration: {
    entityId: reqStr(),
    sessionLabel: reqStr(),
    protocolVersion: reqStr(),
    transportLatencyMs: reqDbl(),
    egressPermitted: reqBool(),
    executionMode: reqChoice(["VALIDATE_ONLY", "VALIDATE_AND_EXECUTE"]),
    validationDigest: reqStr(),
    governanceStatus: reqChoice(["admitted", "passed", "recorded", "blocked"]),
    createdAt: reqTs(),
  },
});

export const actionPublishModelArtifact = defineCreateObjectAction({
  objectType: objMoExModel,
  apiName: "publish-model-artifact",
  displayName: "Publish Model Artifact",
  description: "Mark the MoE model artifact as published and link associated research documentation.",
  status: "active",
  parameterConfiguration: {
    entityId: reqStr(),
    modelFamily: reqStr(),
    modelVariant: reqStr(),
    totalParamCount: reqInt(),
    egressPermitted: reqBool(),
    executionMode: reqChoice(["VALIDATE_ONLY", "VALIDATE_AND_EXECUTE"]),
    validationDigest: reqStr(),
    governanceStatus: reqChoice(["admitted", "passed", "recorded", "blocked"]),
    createdAt: reqTs(),
  },
});

export const actionDeactivateWorker = defineCreateObjectAction({
  objectType: objExpertWorker,
  apiName: "deactivate-worker",
  displayName: "Deactivate Expert Worker",
  description: "Disconnect and deactivate an expert worker tab from the inference hub.",
  status: "active",
  parameterConfiguration: {
    entityId: reqStr(),
    workerLabel: reqStr(),
    expertParamCount: reqInt(),
    gpuBackend: reqStr(),
    egressPermitted: reqBool(),
    executionMode: reqChoice(["VALIDATE_ONLY", "VALIDATE_AND_EXECUTE"]),
    validationDigest: reqStr(),
    governanceStatus: reqChoice(["admitted", "passed", "recorded", "blocked"]),
    createdAt: reqTs(),
  },
});
