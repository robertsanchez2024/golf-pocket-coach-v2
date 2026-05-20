import { useState } from 'react';

function UploadCard() {
    const [file, setFile] = useState<File | null>(null);

    return (
        <div>
            <input
                type="file"
                accept=".mp4,.mov"
                onChange={(e) => {
                    const selectedFile = e.target.files?.[0];
                    if (selectedFile) {
                        setFile(selectedFile);
                    }
                }
            }/>
            {file && <p>{file.name}</p>}
            <button>Upload</button>
        </div>
    );
}

export default UploadCard;