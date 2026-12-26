plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
    id("maven-publish")
}

android {
    namespace = "com.piperplus"
    compileSdk = 35
    // Same pin as :piper-plus-g2p. Without it AGP falls back to its own
    // default NDK (27.0.12077973 for AGP 8.7), which the CI image does not
    // carry, so every Gradle job downloaded a second NDK (~22 s).
    ndkVersion = "27.3.13750724"

    defaultConfig {
        minSdk = 24
        consumerProguardFiles("consumer-rules.pro")

        externalNativeBuild {
            cmake {
                cppFlags("-std=c++17")
                arguments("-DANDROID_STL=c++_shared")
            }
        }

        ndk {
            // arm64-v8a only for now; add "armeabi-v7a", "x86_64" as needed
            abiFilters += "arm64-v8a"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }

    kotlinOptions {
        jvmTarget = "11"
    }

    publishing {
        singleVariant("release") {
            withSourcesJar()
        }
    }
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
}

afterEvaluate {
    publishing {
        publications {
            create<MavenPublication>("release") {
                from(components["release"])

                groupId = "com.piperplus"
                artifactId = "piper-plus"
                // android/gradle.properties is the only source; a missing
                // VERSION_NAME fails the build instead of publishing a stale literal.
                version = project.property("VERSION_NAME") as String

                pom {
                    name.set("piper-plus")
                    description.set("Offline multilingual neural TTS for Android")
                    url.set("https://github.com/ayutaz/piper-plus")

                    licenses {
                        license {
                            name.set("MIT")
                            url.set("https://github.com/ayutaz/piper-plus/blob/dev/LICENSE.md")
                        }
                    }

                    scm {
                        connection.set("scm:git:git://github.com/ayutaz/piper-plus.git")
                        url.set("https://github.com/ayutaz/piper-plus")
                    }
                }
            }
        }

        repositories {
            maven {
                name = "GitHubPackages"
                url = uri("https://maven.pkg.github.com/ayutaz/piper-plus")
                credentials {
                    username = System.getenv("GITHUB_ACTOR") ?: ""
                    password = System.getenv("GITHUB_TOKEN") ?: ""
                }
            }
        }
    }
}

// JniBindingContractTest reads these sources at run time (it compares the
// Kotlin bridge, the JNI exports and the C API header). Declaring them as
// inputs makes a change to any of them rerun the test instead of replaying a
// cached pass.
tasks.withType<Test>().configureEach {
    inputs.files(
        "src/main/java/com/piperplus/PiperPlusNative.kt",
        "src/main/java/com/piperplus/PiperPlus.kt",
        "src/main/cpp/piper_plus_jni.cpp",
        "../../src/cpp/piper_plus.h",
    ).withPropertyName("jniContractSources").withPathSensitivity(PathSensitivity.RELATIVE)
}
