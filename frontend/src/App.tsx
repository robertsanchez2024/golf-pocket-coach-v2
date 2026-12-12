import Navbar from './components/Navbar'
import Hero from './components/Hero'
import Footer from './components/Footer'
import MetricCard from './components/MetricCard'
import UploadCard from './components/UploadCard'

function App() {
  return (
    <div className="min-h-screen flex flex-col bg-green-50">
      <Navbar />
      <Hero />
      <UploadCard />
      <div className="flex gap-4 p-4">
        <MetricCard zone="hips" label="Hip hinge" value={16.6} status="low" proRange={[35, 45]} />
        <MetricCard zone="knees" label="Knee flex" value={16.6} status="good" proRange={[15, 25]} />
      </div>
      <Footer />
    </div>
  )
}

export default App
