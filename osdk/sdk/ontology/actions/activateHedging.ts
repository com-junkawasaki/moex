import type {
  ActionDefinition,
  ActionMetadata,
  ActionParam,
  ActionReturnTypeForOptions,
  ApplyActionOptions,
  ApplyBatchActionOptions,
} from '@osdk/client';
import { $osdkMetadata } from '../../OntologyMetadata.js';

export namespace activateHedging {
  // Represents the definition of the parameters for the action
  export type ParamsDefinition = {
    canonicalTargetId: {
      displayName: 'CanonicalTargetId';
      multiplicity: false;
      nullable: true;
      type: 'string';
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
    governanceStatus: {
      displayName: 'GovernanceStatus';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    hedgeThresholdMs: {
      displayName: 'HedgeThresholdMs';
      multiplicity: false;
      nullable: false;
      type: 'double';
    };
    hedgingEnabled: {
      displayName: 'HedgingEnabled';
      multiplicity: false;
      nullable: false;
      type: 'boolean';
    };
    isActive: {
      displayName: 'IsActive';
      multiplicity: false;
      nullable: true;
      type: 'boolean';
    };
    maxConcurrentDispatches: {
      displayName: 'MaxConcurrentDispatches';
      multiplicity: false;
      nullable: true;
      type: 'integer';
    };
    ontologyVerificationState: {
      displayName: 'OntologyVerificationState';
      multiplicity: false;
      nullable: true;
      type: 'string';
    };
    policyLabel: {
      displayName: 'PolicyLabel';
      multiplicity: false;
      nullable: false;
      type: 'string';
    };
    repositoryAnchorId: {
      displayName: 'RepositoryAnchorId';
      multiplicity: false;
      nullable: true;
      type: 'string';
    };
    tailLatencyTargetMs: {
      displayName: 'TailLatencyTargetMs';
      multiplicity: false;
      nullable: true;
      type: 'double';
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
  };

  /**
   * Enable hedged dispatch on the policy to mitigate tail latency across expert workers.
   */
  export interface Params {
    readonly canonicalTargetId?: ActionParam.PrimitiveType<'string'> | null;

    readonly createdAt: ActionParam.PrimitiveType<'timestamp'>;

    readonly egressPermitted: ActionParam.PrimitiveType<'boolean'>;

    readonly entityId: ActionParam.PrimitiveType<'string'>;

    readonly executionMode: ActionParam.PrimitiveType<'string'>;

    readonly governanceStatus: ActionParam.PrimitiveType<'string'>;

    readonly hedgeThresholdMs: ActionParam.PrimitiveType<'double'>;

    readonly hedgingEnabled: ActionParam.PrimitiveType<'boolean'>;

    readonly isActive?: ActionParam.PrimitiveType<'boolean'> | null;

    readonly maxConcurrentDispatches?: ActionParam.PrimitiveType<'integer'> | null;

    readonly ontologyVerificationState?: ActionParam.PrimitiveType<'string'> | null;

    readonly policyLabel: ActionParam.PrimitiveType<'string'>;

    readonly repositoryAnchorId?: ActionParam.PrimitiveType<'string'> | null;

    readonly tailLatencyTargetMs?: ActionParam.PrimitiveType<'double'> | null;

    readonly updatedAt?: ActionParam.PrimitiveType<'timestamp'> | null;

    readonly validationDigest: ActionParam.PrimitiveType<'string'>;
  }

  // Represents a fqn of the action
  export interface Signatures {
    /**
     * Enable hedged dispatch on the policy to mitigate tail latency across expert workers.
     */
    applyAction<OP extends ApplyActionOptions>(
      args: activateHedging.Params,
      options?: OP,
    ): Promise<ActionReturnTypeForOptions<OP>>;

    batchApplyAction<OP extends ApplyBatchActionOptions>(
      args: ReadonlyArray<activateHedging.Params>,
      options?: OP,
    ): Promise<ActionReturnTypeForOptions<OP>>;
  }
}

/**
 * Enable hedged dispatch on the policy to mitigate tail latency across expert workers.
 *
 * **Note on null values:** _For optional parameters, explicitly providing a null value instead of undefined
 * can change the behavior of the applied action. If prefills are configured, null prevents them
 * from being applied. If a parameter modifies an object's property, null will clear the data from
 * the object, whereas undefined would not modify that property._
 * @param {ActionParam.PrimitiveType<"string">} [canonicalTargetId]
 * @param {ActionParam.PrimitiveType<"timestamp">} createdAt
 * @param {ActionParam.PrimitiveType<"boolean">} egressPermitted
 * @param {ActionParam.PrimitiveType<"string">} entityId
 * @param {ActionParam.PrimitiveType<"string">} executionMode
 * @param {ActionParam.PrimitiveType<"string">} governanceStatus
 * @param {ActionParam.PrimitiveType<"double">} hedgeThresholdMs
 * @param {ActionParam.PrimitiveType<"boolean">} hedgingEnabled
 * @param {ActionParam.PrimitiveType<"boolean">} [isActive]
 * @param {ActionParam.PrimitiveType<"integer">} [maxConcurrentDispatches]
 * @param {ActionParam.PrimitiveType<"string">} [ontologyVerificationState]
 * @param {ActionParam.PrimitiveType<"string">} policyLabel
 * @param {ActionParam.PrimitiveType<"string">} [repositoryAnchorId]
 * @param {ActionParam.PrimitiveType<"double">} [tailLatencyTargetMs]
 * @param {ActionParam.PrimitiveType<"timestamp">} [updatedAt]
 * @param {ActionParam.PrimitiveType<"string">} validationDigest
 */
export interface activateHedging extends ActionDefinition<activateHedging.Signatures> {
  __DefinitionMetadata?: {
    apiName: 'activateHedging';
    description: 'Enable hedged dispatch on the policy to mitigate tail latency across expert workers.';
    displayName: 'Activate Hedging';
    modifiedEntities: {
      DispatchPolicy: {
        created: true;
        modified: false;
      };
    };
    parameters: activateHedging.ParamsDefinition;
    rid: 'ri.action.activate-hedging';
    status: 'ACTIVE';
    type: 'action';
    unsanitizedApiName: 'activate-hedging';

    signatures: activateHedging.Signatures;
  };
  apiName: 'activateHedging';
  type: 'action';
  unsanitizedApiName: 'activate-hedging';
  osdkMetadata: typeof $osdkMetadata;
}

export const activateHedging: activateHedging = {
  apiName: 'activateHedging',
  type: 'action',
  unsanitizedApiName: 'activate-hedging',
  osdkMetadata: $osdkMetadata,
};
