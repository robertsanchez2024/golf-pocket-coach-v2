import Navbar from './components/Navbar'
import Hero from './components/Hero'
import Footer from './components/Footer'

function App() {
  return (
    <div className="min-h-screen flex flex-col bg-green-50">
      <Navbar />
      <Hero />
      <Footer/>
    </div>
  )
}

export default App
