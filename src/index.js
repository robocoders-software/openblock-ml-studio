import 'regenerator-runtime/runtime';

export {default}                       from './components/ml-studio-app/ml-studio-app.jsx';
export {default as MLStudioApp}        from './components/ml-studio-app/ml-studio-app.jsx';
export {default as MLProjectsPage}     from './components/ml-projects-page/ml-projects-page.jsx';
export {default as CreateProjectModal} from './components/create-project-modal/create-project-modal.jsx';
export {default as MLTrainingPage}     from './components/ml-training-page/ml-training-page.jsx';

/* Engine utilities (for use by the Blocks extensions) */
export * from './lib/ml-engine.js';

/* Persistence helpers (load functions call setActiveModel internally) */
export {loadImageProject, loadAudioProject, loadTextProject, activateStoredModel} from './lib/project-persistence.js';

/* Browser-native .rcml import/export (works without Electron) */
export {
    exportProjectToRcml, importRcmlFile,
    ML_PROJECTS_STORAGE_KEY, ML_PROJECTS_CHANGED_EVENT, loadWebMLProjects, addWebMLProject,
    readModelRef, addModelRefToProject
} from './lib/rcml-bundle.js';
