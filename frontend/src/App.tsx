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
      <UploadCard/>
      <div className="flex gap-4 p-4">
        <MetricCard label="Knee Flex" value={16.5} status="good" proRange={[15, 25]} />
        <MetricCard label="Spine Tilt" value={2.4} status="shoulders too level" proRange={[3, 10]} />
        <MetricCard label="Hip Hinge" value={16.6} status="standing too upright" proRange={[30, 45]} />
      </div>
      <Footer/>
    </div>
  )
}

export default App
