# Adding a provider

Follow the [provider checklist](instructor/v2/README.md#adding-a-new-provider)
and [architecture guide](docs/architecture.md). Use the existing gateway
implementation when the provider speaks the same protocol.

Before proposing a default, document its supported SDK range, model family
and endpoint. Verify request bodies, completion parsing, retry behavior and
early stream closure with synthetic provider data. Record which checks ran
offline and which required a live account. Keep credentials, customer
messages and real provider responses out of fixtures.
