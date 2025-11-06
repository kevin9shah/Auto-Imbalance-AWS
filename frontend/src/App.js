import React, { useState } from 'react';
import styled from 'styled-components';
import GlobalStyles from './GlobalStyles';
import Dropzone from './components/Dropzone';
import Results from './components/Results';

const Title = styled.h1`
  font-size: 3rem;
  text-align: center;
  color: #61dafb;
  text-shadow: 0 0 10px #61dafb, 0 0 20px #61dafb, 0 0 30px #61dafb;
  margin-bottom: 2rem;
`;

function App() {
  const [results, setResults] = useState(null);

  return (
    <>
      <GlobalStyles />
      <Title>AutoImbalance</Title>
      <Dropzone setResults={setResults} />
      {results && <Results results={results} />}
    </>
  );
}

export default App;