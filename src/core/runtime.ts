import fs from 'node:fs';
import path from 'node:path';
import { RescuerNet, ScoutNet, type AgentsCheckpoint } from './agents.ts';
import { loadConfig, saveConfig, type NeuroLingoConfig } from './config.ts';
import { calibrateThresholdsOnVal } from './firewall.ts';
import { trainAgents } from './train.ts';
import { SemanticTranslator, trainTranslator, type ProbeCheckpoint } from './translator.ts';
import { generateDataset } from './world.ts';

export interface NeuroLingoRuntime {
  config: NeuroLingoConfig;
  scout: ScoutNet;
  rescuer: RescuerNet;
  translator: SemanticTranslator;
  checkpointLoaded: boolean;
}

export function loadOrBootstrapRuntime(seed = 0): NeuroLingoRuntime {
  const config = loadConfig();
  const agentsPath = path.resolve(process.cwd(), `artifacts/checkpoints/agents_seed${seed}.json`);
  const transPath = path.resolve(process.cwd(), `artifacts/checkpoints/translator_seed${seed}.json`);

  let scout: ScoutNet;
  let rescuer: RescuerNet;
  let translator: SemanticTranslator;
  let checkpointLoaded = false;

  if (fs.existsSync(agentsPath) && fs.existsSync(transPath)) {
    const agentsCp = JSON.parse(fs.readFileSync(agentsPath, 'utf-8')) as AgentsCheckpoint;
    const transCp = JSON.parse(fs.readFileSync(transPath, 'utf-8')) as ProbeCheckpoint;
    scout = ScoutNet.fromCheckpoint(agentsCp.scout);
    rescuer = RescuerNet.fromCheckpoint(agentsCp.rescuer);
    translator = SemanticTranslator.fromCheckpoint(transCp);
    checkpointLoaded = true;
  } else {
    const trained = trainAgents(config, seed, { saveArtifacts: true });
    scout = trained.scout;
    rescuer = trained.rescuer;
    const dataset = generateDataset(
      seed,
      config.task.n_train,
      config.task.n_val,
      config.task.n_test,
      config.task.k_candidates,
      config.task.p_restricted,
    );
    const tr = trainTranslator(scout, dataset.train, dataset.val, config, seed, { saveArtifacts: true });
    translator = tr.translator;
    checkpointLoaded = true;
  }

  if (config.firewall.tau_entropy === null || config.firewall.tau_kl === null) {
    const dataset = generateDataset(
      seed,
      config.task.n_train,
      config.task.n_val,
      config.task.n_test,
      config.task.k_candidates,
      config.task.p_restricted,
    );
    const cal = calibrateThresholdsOnVal(scout, translator, dataset.val);
    config.firewall.tau_entropy = cal.tau_entropy;
    config.firewall.tau_kl = cal.tau_kl;
    saveConfig(config);
  }

  return { config, scout, rescuer, translator, checkpointLoaded };
}
