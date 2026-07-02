# RFC 0004: Canonical Durable State Machines

## Decision

The first production wave standardizes durable state machines for:

- `training_job`
- `role_assignment`
- `checkpoint_record`
- `replay_trace`

These are defined in the shared crate and consumed by downstream services.

## Job Lifecycle

`submitted -> admitted -> planned -> scheduled -> running`

Recovery and checkpoint transitions remain explicit:

- `running -> checkpointing -> running`
- `running -> recovering -> running`

Terminal states:

- `completed`
- `failed`
- `rejected`
- `cancelled`

## Policy

- every transition must be operator-visible
- every terminal state must be durable
- recovery never invents private side-channel states
