import type {
  ActionDefinition,
  ActionMetadata,
  ActionParam,
  ActionReturnTypeForOptions,
  ApplyActionOptions,
  ApplyBatchActionOptions,
} from '@osdk/client';
import { $osdkMetadata } from '../../OntologyMetadata.js';

export namespace deactivateWorker {
  // Represents the definition of the parameters for the action
  export type ParamsDefinition = {
    canonicalTargetId: {
      displayName: 'CanonicalTargetId';
      multiplicity: false;
      nullable: true;
      type: 'string';
    };
    computeShaderCount: {
      displayName: 'ComputeShaderCount';
      multiplicity: false;
      nullable: true;
      type: 'integer';
    };
    createdAt: {
      displayName: 'CreatedAt';
      multiplicity: false;
      nullable: false;
      type: 'timestamp';
    };
    egressPermitted: {
      displayName: 'EgressPermitted';
      multiplicity: false;
      nullable: false;
      type: 'boolean';
    };
    entityId: {
      displayName: 'EntityId';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    executionMode: {
      displayName: 'ExecutionMode';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    expertParamCount: {
      displayName: 'ExpertParamCount';
      multiplicity: false;
      nullable: false;
      type: 'integer';
    };
    governanceStatus: {
      displayName: 'GovernanceStatus';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    gpuBackend: {
      displayName: 'GpuBackend';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    isConnected: {
      displayName: 'IsConnected';
      multiplicity: false;
      nullable: true;
      type: 'boolean';
    };
    lastPing: {
      displayName: 'LastPing';
      multiplicity: false;
      nullable: true;
      type: 'timestamp';
    };
    ontologyVerificationState: {
      displayName: 'OntologyVerificationState';
      multiplicity: false;
      nullable: true;
      type: 'string';
    };
    repositoryAnchorId: {
      displayName: 'RepositoryAnchorId';
      multiplicity: false;
      nullable: true;
      type: 'string';
    };
    updatedAt: {
      displayName: 'UpdatedAt';
      multiplicity: false;
      nullable: true;
      type: 'timestamp';
    };
    validationDigest: {
      displayName: 'ValidationDigest';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    workerLabel: {
      displayName: 'WorkerLabel';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
  };

  /**
   * Disconnect and deactivate an expert worker tab from the inference hub.
   */
  export interface Params {
    readonly canonicalTargetId?: ActionParam.PrimitiveType<'string'> | null;

    readonly computeShaderCount?: ActionParam.PrimitiveType<'integer'> | null;

    readonly createdAt: ActionParam.PrimitiveType<'timestamp'>;

    readonly egressPermitted: ActionParam.PrimitiveType<'boolean'>;

    readonly entityId: ActionParam.PrimitiveType<'string'>;

    readonly executionMode: ActionParam.PrimitiveType<'string'>;

    readonly expertParamCount: ActionParam.PrimitiveType<'integer'>;

    readonly governanceStatus: ActionParam.PrimitiveType<'string'>;

    readonly gpuBackend: ActionParam.PrimitiveType<'string'>;

    readonly isConnected?: ActionParam.PrimitiveType<'boolean'> | null;

    readonly lastPing?: ActionParam.PrimitiveType<'timestamp'> | null;

    readonly ontologyVerificationState?: ActionParam.PrimitiveType<'string'> | null;

    readonly repositoryAnchorId?: ActionParam.PrimitiveType<'string'> | null;

    readonly updatedAt?: ActionParam.PrimitiveType<'timestamp'> | null;

    readonly validationDigest: ActionParam.PrimitiveType<'string'>;

    readonly workerLabel: ActionParam.PrimitiveType<'string'>;
  }

  // Represents a fqn of the action
  export interface Signatures {
    /**
     * Disconnect and deactivate an expert worker tab from the inference hub.
     */
    applyAction<OP extends ApplyActionOptions>(
      args: deactivateWorker.Params,
      options?: OP,
    ): Promise<ActionReturnTypeForOptions<OP>>;

    batchApplyAction<OP extends ApplyBatchActionOptions>(
      args: ReadonlyArray<deactivateWorker.Params>,
      options?: OP,
    ): Promise<ActionReturnTypeForOptions<OP>>;
  }
}

/**
 * Disconnect and deactivate an expert worker tab from the inference hub.
 *
 * **Note on null values:** _For optional parameters, explicitly providing a null value instead of undefined
 * can change the behavior of the applied action. If prefills are configured, null prevents them
 * from being applied. If a parameter modifies an object's property, null will clear the data from
 * the object, whereas undefined would not modify that property._
 * @param {ActionParam.PrimitiveType<"string">} [canonicalTargetId]
 * @param {ActionParam.PrimitiveType<"integer">} [computeShaderCount]
 * @param {ActionParam.PrimitiveType<"timestamp">} createdAt
 * @param {ActionParam.PrimitiveType<"boolean">} egressPermitted
 * @param {ActionParam.PrimitiveType<"string">} entityId
 * @param {ActionParam.PrimitiveType<"string">} executionMode
 * @param {ActionParam.PrimitiveType<"integer">} expertParamCount
 * @param {ActionParam.PrimitiveType<"string">} governanceStatus
 * @param {ActionParam.PrimitiveType<"string">} gpuBackend
 * @param {ActionParam.PrimitiveType<"boolean">} [isConnected]
 * @param {ActionParam.PrimitiveType<"timestamp">} [lastPing]
 * @param {ActionParam.PrimitiveType<"string">} [ontologyVerificationState]
 * @param {ActionParam.PrimitiveType<"string">} [repositoryAnchorId]
 * @param {ActionParam.PrimitiveType<"timestamp">} [updatedAt]
 * @param {ActionParam.PrimitiveType<"string">} validationDigest
 * @param {ActionParam.PrimitiveType<"string">} workerLabel
 */
export interface deactivateWorker extends ActionDefinition<deactivateWorker.Signatures> {
  __DefinitionMetadata?: {
    apiName: 'deactivateWorker';
    description: 'Disconnect and deactivate an expert worker tab from the inference hub.';
    displayName: 'Deactivate Expert Worker';
    modifiedEntities: {
      ExpertWorker: {
        created: true;
        modified: false;
      };
    };
    parameters: deactivateWorker.ParamsDefinition;
    rid: 'ri.action.deactivate-worker';
    status: 'ACTIVE';
    type: 'action';
    unsanitizedApiName: 'deactivate-worker';

    signatures: deactivateWorker.Signatures;
  };
  apiName: 'deactivateWorker';
  type: 'action';
  unsanitizedApiName: 'deactivate-worker';
  osdkMetadata: typeof $osdkMetadata;
}

export const deactivateWorker: deactivateWorker = {
  apiName: 'deactivateWorker',
  type: 'action',
  unsanitizedApiName: 'deactivate-worker',
  osdkMetadata: $osdkMetadata,
};
