plugins {
    id("com.android.application")
}

android {
    namespace = "com.bitnet.android"
    compileSdk = 35
    ndkVersion = System.getenv("NDK_VERSION") ?: "27.0.12077973"

    defaultConfig {
        applicationId = "com.bitnet.android"
        minSdk = 31
        targetSdk = 35
        versionCode = 36
        versionName = "1.0"

        externalNativeBuild {
            cmake {
                arguments += listOf("-DANDROID_STL=c++_static")
                targets += "bitnet_engine"
            }
        }
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }

    testOptions { unitTests.isIncludeAndroidResources = true }

    signingConfigs {
        create("stable") {
            storeFile = file("../keystore/bitnet-debug.p12")
            storePassword = "bitnetdebug"
            keyAlias = "bitnet"
            keyPassword = "bitnetdebug"
        }
    }

    buildTypes {
        debug {
            signingConfig = signingConfigs.getByName("stable")
        }
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("stable")
        }
    }
}

dependencies {
    implementation("org.mozilla:rhino:1.7.15")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.14.1")
}
