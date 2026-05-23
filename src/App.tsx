import { Dashboard } from './pages/Dashboard';

function App() {
  // EMERGENCY BYPASS: Force enter dashboard while debugging cloud connectivity
  const session = { user: { id: 'guest' } };
  const loading = false;

  return (
    <div className="App">
      <Dashboard />
    </div>
  );
}

export default App;
