// SmartDesk AI on Azure App Service (Web App for Containers).
// Creates: a container registry, a managed identity, an App Service plan and the web app. The identity
// may pull images and read secrets from your EXISTING Key Vault; nothing else (Postgres, Redis, the
// vault) is created or touched here.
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
param imageTag string = 'latest'
@description('B2 (2 cores, 3.5 GB) is the smallest size that runs the reranker comfortably.')
param planSku string = 'B2'

var acrPull = '7f951dda-4ed3-4680-a7ca-43fe172d538d'
var secretsUser = '4633458b-17de-40ea-b6fe-8be2ec6c1cbc'
var siteName = '${appName}-${uniqueString(resourceGroup().id)}'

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
module vaultRole 'vault-role.bicep' = {
  name: 'vault-role'
  scope: resourceGroup(keyVaultResourceGroup)
  params: {
    keyVaultName: keyVaultName
    principalId: identity.properties.principalId
    roleDefinitionGuid: secretsUser
  }
}

resource plan 'Microsoft.Web/serverfarms@2023-12-01' = {
  name: '${appName}-plan'
  location: location
  kind: 'linux'
  sku: { name: planSku }
  properties: { reserved: true }
}

resource site 'Microsoft.Web/sites@2023-12-01' = if (deployApp) {
  name: siteName
  location: location
  kind: 'app,linux,container'
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: { '${identity.id}': {} }
  }
  dependsOn: [pullRole, vaultRole]
  properties: {
    serverFarmId: plan.id
    httpsOnly: true
    clientAffinityEnabled: true // the chat keeps a live connection to one copy
    siteConfig: {
      linuxFxVersion: 'DOCKER|${registry.properties.loginServer}/${appName}:${imageTag}'
      acrUseManagedIdentityCreds: true
      acrUserManagedIdentityID: identity.properties.clientId
      alwaysOn: planSku != 'F1' && planSku != 'D1' // the free and shared plans do not allow Always On
      webSocketsEnabled: true // the chat page needs web sockets
      http20Enabled: true
      ftpsState: 'Disabled'
      minTlsVersion: '1.2'
      appSettings: [
        { name: 'WEBSITES_PORT', value: '8000' }
        { name: 'WEBSITES_ENABLE_APP_SERVICE_STORAGE', value: 'false' }
        { name: 'WEBSITES_CONTAINER_START_TIME_LIMIT', value: '600' } // allow time to load the models
        { name: 'KEY_VAULT_URL', value: keyVaultUrl }
        { name: 'KEY_VAULT_INTERACTIVE', value: 'false' }
        { name: 'AZURE_TENANT_ID', value: tenantId }
        // Tells Azure which identity to use; DefaultAzureCredential reads it for managed identity.
        { name: 'AZURE_CLIENT_ID', value: identity.properties.clientId }
        // The browser sign-in of the MCP backend cannot run in a container: use Jira's REST API.
        { name: 'JIRA_BACKEND', value: 'rest' }
      ]
    }
  }
}

output registryName string = registry.name
output registryLoginServer string = registry.properties.loginServer
output siteName string = siteName
output appUrl string = deployApp ? 'https://${site!.properties.defaultHostName}' : ''
