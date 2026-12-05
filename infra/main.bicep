// SmartDesk AI on Azure Container Apps.
// Creates: Log Analytics, a container registry, a managed identity, a Container Apps environment and
// the app. The identity may pull images and read secrets from your EXISTING Key Vault; nothing else
// (Postgres, Redis, the vault) is created or touched here.
//
// Deployed in two passes by .github/workflows/deploy.yml: first with deployApp=false (so the registry
// exists), then, after the image is built into it, with deployApp=true.

targetScope = 'resourceGroup'

param location string = resourceGroup().location
param appName string = 'smartdesk-ai'
@description('Registry name: 5-50 letters and digits, globally unique.')
param registryName string
param keyVaultName string
param keyVaultResourceGroup string
param keyVaultUrl string
param tenantId string = subscription().tenantId
param deployApp bool = false
@description('false if the identity smartdesk-ai-id was given Key Vault Secrets User on the vault by hand.')
param assignVaultRole bool = true
param imageTag string = 'latest'

var acrPull = '7f951dda-4ed3-4680-a7ca-43fe172d538d'
var secretsUser = '4633458b-17de-40ea-b6fe-8be2ec6c1cbc'

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${appName}-logs'
  location: location
  properties: { sku: { name: 'PerGB2018' }, retentionInDays: 30 }
}

resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: registryName
  location: location
  sku: { name: 'Basic' }
  properties: { adminUserEnabled: false }
}

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${appName}-id'
  location: location
}

resource pullRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(registry.id, identity.id, acrPull)
  scope: registry
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', acrPull)
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// The vault lives in another resource group, so its role assignment is a module scoped there.
module vaultRole 'vault-role.bicep' = if (assignVaultRole) {
  name: 'vault-role'
  scope: resourceGroup(keyVaultResourceGroup)
  params: {
    keyVaultName: keyVaultName
    principalId: identity.properties.principalId
    roleDefinitionGuid: secretsUser
  }
}

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${appName}-env'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = if (deployApp) {
  name: appName
  location: location
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: { '${identity.id}': {} }
  }
  dependsOn: [pullRole, vaultRole]
  properties: {
    managedEnvironmentId: environment.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        stickySessions: { affinity: 'sticky' } // the chat keeps a live connection to one copy
      }
      registries: [{ server: registry.properties.loginServer, identity: identity.id }]
    }
    template: {
      containers: [
        {
          name: appName
          image: '${registry.properties.loginServer}/${appName}:${imageTag}'
          resources: { cpu: json('1.0'), memory: '2Gi' }
          env: [
            { name: 'KEY_VAULT_URL', value: keyVaultUrl }
            { name: 'KEY_VAULT_INTERACTIVE', value: 'false' }
            { name: 'AZURE_TENANT_ID', value: tenantId }
            // Tells Azure which identity to use; DefaultAzureCredential reads it for managed identity.
            { name: 'AZURE_CLIENT_ID', value: identity.properties.clientId }
            // The browser sign-in of the MCP backend cannot run in a container: use Jira's REST API.
            { name: 'JIRA_BACKEND', value: 'rest' }
          ]
        }
      ]
      scale: { minReplicas: 1, maxReplicas: 1 } // always on: one copy runs all the time
    }
  }
}

output registryName string = registry.name
output registryLoginServer string = registry.properties.loginServer
output identityPrincipalId string = identity.properties.principalId
output appUrl string = deployApp ? 'https://${app!.properties.configuration.ingress.fqdn}' : ''
