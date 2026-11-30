import React, { createContext, useContext, useState } from 'react';

interface SubjectContextValue {
  subjectCode: string;
  setSubjectCode: (code: string) => void;
}

const SubjectContext = createContext<SubjectContextValue>({
  subjectCode: 'PARTICIPANT-001',
  setSubjectCode: () => {},
});

const STORAGE_KEY = 'neurotrace_x_subject_code';

export const SubjectProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [subjectCode, setSubjectCodeState] = useState<string>(() => {
    return localStorage.getItem(STORAGE_KEY) || 'PARTICIPANT-001';
  });

  const setSubjectCode = (code: string) => {
    const clean = code.trim() || 'PARTICIPANT-001';
    localStorage.setItem(STORAGE_KEY, clean);
    setSubjectCodeState(clean);
  };

  return (
    <SubjectContext.Provider value={{ subjectCode, setSubjectCode }}>
      {children}
    </SubjectContext.Provider>
  );
};

export function useSubject() {
  return useContext(SubjectContext);
}
