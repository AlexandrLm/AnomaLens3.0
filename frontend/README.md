# AnomaLens 3.0 - Frontend

Frontend application for the AnomaLens 3.0 anomaly detection system, built with React, TypeScript and Material UI 7.

## Interface

### Main interface
- Modern, responsive interface built with Material UI 7
- Navigation menu that clearly shows the current section
- Adaptive design for different devices

### Multi-level anomaly detection
- Interactive page that visualizes the system status
- Step-by-step interface showing which detector levels are trained
- Tabs for moving between the parts of the system:
  - System status: overall readiness and the state of each detector
  - Anomaly detection: parameter setup and detection runs
  - Results: detailed statistics for completed detection runs

### Detection settings form
- Clear interface with basic and advanced settings
- Sliders for adjusting the sensitivity of the system
- Tooltips that help the user
- Visual summary of the results after a run

### Anomaly history
- Table with full information about detected anomalies
- Pagination for browsing large amounts of data
- Filtering and sorting of results

## Technologies

The project uses the following main technologies:
- React 19
- TypeScript
- Material UI 7
- React Router 7
- Vite for building the project
- Axios for working with the API

## Getting started

### Installation
```bash
npm install
```

### Development
```bash
npm run dev
```

### Production build
```bash
npm run build
```

## Project structure

- `/src` - application source code
  - `/components` - reusable UI components
  - `/layouts` - page layout components
  - `/pages` - application pages
  - `/services` - services for working with the API
  - `/types` - TypeScript types and interfaces
  - `/theme` - Material UI theme settings

## Implementation notes

- Full pagination support in the API and the interface
- Modern component approach using React Hooks
- All components and data are typed with TypeScript
- Integration with the AnomaLens 3.0 REST API

## Architecture

The project is built with the following technologies:

- **React**: library for building user interfaces
- **TypeScript**: typed JavaScript for more reliable code
- **Vite**: fast build tool for modern web applications
- **Material UI**: component library for a modern, responsive UI
- **MUI X Data Grid**: for tabular data with pagination and filtering
- **Axios**: for HTTP requests to the backend API

### Project structure

```
frontend/
├── public/              # Static files
├── src/                 # Source code
│   ├── assets/          # Images, icons and other static resources
│   ├── components/      # Reusable components
│   ├── contexts/        # React contexts for state management
│   ├── hooks/           # Custom React hooks
│   ├── layouts/         # Page layout components
│   ├── pages/           # Page components
│   ├── services/        # Services for working with the API
│   ├── theme/           # Material UI theme settings
│   ├── types/           # TypeScript types and interfaces
│   ├── utils/           # Helper functions
│   ├── App.tsx          # Root application component
│   ├── main.tsx         # Application entry point
│   └── index.css        # Global styles
├── package.json         # Dependencies and scripts
└── vite.config.ts       # Vite configuration
```

## Key components

### Pages (pages/)

- **ModelOverviewPage**: overview of the anomaly detection models, their status and management
- **AnomalyHistoryPage**: history of detected anomalies with filtering and visualization
- **TaskStatusPage**: monitoring of background tasks (training, detection)
- **NotFoundPage**: 404 page for unknown routes

### Components (components/)

- **AnomalyTable**: table with a paginated list of anomalies
- **AnomalyCard**: card with a short summary of an anomaly
- **AnomalyDetailView**: detailed view of an anomaly with its context
- **AnomalyCharts**: charts for visualizing anomalies
- **ModelCard**: card with information about an anomaly detection model
- **ScoreChip**: visualization of the anomaly score
- **TaskMonitor**: displays the status of a task

## API integration

The application talks to the backend through a REST API. Main endpoints:

### 1. Anomalies

- `GET /api/anomalies/`: paginated list of anomalies
  ```typescript
  // Response format:
  {
    total: number;    // Total number of records
    items: Anomaly[]; // Items on the current page
  }
  ```

- `GET /api/anomalies/{anomaly_id}`: details of an anomaly
- `GET /api/anomalies/{anomaly_id}/context`: context of an anomaly (order details)
- `POST /api/anomalies/train`: start model training
- `POST /api/anomalies/detect`: start anomaly detection with a specific model
- `POST /api/anomalies/detect/ensemble`: start anomaly detection with a model ensemble
- `GET /api/anomalies/models/status`: status of the ensemble models
- `GET /api/anomalies/task_status/{task_id}`: status of a background task

### 2. Multi-level system

- `GET /api/multilevel/status`: training status of the multi-level system
- `GET /api/multilevel/config`: current configuration of the multi-level system
- `POST /api/multilevel/config`: update the configuration of the multi-level system
- `POST /api/multilevel/train`: start training the multi-level system
- `POST /api/multilevel/detect`: start anomaly detection with the multi-level system
- `GET /api/multilevel/available-detectors`: list of available detector types

### Working with pagination

The application handles paginated data as follows:

1. The `getAnomalies()` service returns an object with `total` and `items` fields
2. UI components use `total` to show the total number of records and to set up pagination
3. The data in `items` is shown in table or card components

## Installation and running

1. Install dependencies:
```bash
npm install
```

2. Run in development mode:
```bash
npm run dev
```

3. Build for production:
```bash
npm run build
```

## Configuration

- **API URL**: the base API URL is set with the `VITE_API_BASE_URL` environment variable and defaults to `/api`
- **Theme**: Material UI theme settings are in the `src/theme/` directory
