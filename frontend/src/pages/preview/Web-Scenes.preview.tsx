import React from 'react';
import { ScenesStep } from '../../components/analysis/ScenesStep';

export const WebScenesPreview: React.FC = () => {
  return (
    <ScenesStep
      previewMode={true}
      nickname="안전운전123"
      recommendedTimes={[5.0, 6.0]}
      aiSupported={true}
    />
  );
};

export default WebScenesPreview;
